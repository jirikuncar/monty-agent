# MCP servers as files in the sandbox

A proof of concept after [openai/mcpfs](https://github.com/openai/mcpfs), which mounts MCP servers as a read-only
FUSE or virtio-fs filesystem: tools are executable scripts whose comment header is their help, resources and skills are
files, and a `search` command greps the catalog. Here the same tree is served to Monty through its `os=` handler, so
model-written code finds tools by listing directories and calls them by writing files.

```sh
uv run --extra mcpfs host.py examples/mcpfs_agent.py "Which 3 titles sold best in November 2026?" \
  --mcp 'bookshop=stdio:python examples/mcp_bookshop.py' --model anthropic:claude-sonnet-5-5 -v
uv run --extra mcpfs bench/mcpfs_eval.py --model anthropic:claude-sonnet-5-5 --out bench/results
```

## Layout

| Path in the `run_python` sandbox                       | openai/mcpfs                       | Read gives                         |
| ------------------------------------------------------ | ---------------------------------- | ---------------------------------- |
| `/mcp/README.md`                                       | (none)                             | how to use the mount               |
| `/mcp/<server>/tools/<name>`                           | `tools/<name>` (Bash script)       | description, argument and result JSON schemas |
| `/mcp/<server>/resources/<scheme>/<authority>/<path>`  | `resources/<scheme>/<authority>/<path>` | resource contents, fetched on read |
| `open(tool, 'wb+')`: write, `seek(0)`, read             | execute the script; its helper's fd carries arguments and result | the JSON result of this call |

Monty has no `exec`, so a call is one read-write open of the tool file:

```python
with open('/mcp/bookshop/tools/get_stock', 'wb+') as f:
    f.write(json.dumps({'sku': 'BK-001'}).encode())
    f.seek(0)
    stock = json.loads(f.read())
```

The open gets a call of its own; the first read runs the tool (a tool error raises `OSError` with its message) and
later reads of that handle return the same result. Reading the tool file with plain `open`/`read_text` still gives its
help. `--mcp-calls run` swaps this for a host function, `run(path, **args)`, that returns the result. As in mcpfs, discovery runs once per mount, everything is
read-only, `structuredContent` is preferred over the content blocks, and a single text block comes back as a string.
Not ported: skills, `search`, xattrs, multi-server merged views, the resource cache and subscriptions.

Code:

- [`mcpfs.py`](../mcpfs.py): `McpFS`, the `os=` handler over an in-memory `OSAccess` tree of help files, per-open
  calls, and `run`.
  MCP clients live on their own thread and event loop, so the sandbox calls them synchronously.
- [`host.py`](../host.py): `Sandbox(mcp={'name': 'stdio:...' | 'https://...'})` / `--mcp NAME=SPEC`. The mount and
  `run` reach only `run_python` child sandboxes; `host.mcp_tools()`/`host.mcp_call()` serve the direct baseline.
- [`examples/mcpfs_agent.py`](../examples/mcpfs_agent.py): one tool, `run_python`; MCP is only reachable as files.
- [`examples/mcp_direct_agent.py`](../examples/mcp_direct_agent.py): every MCP tool as a function tool (the usual
  Pydantic AI `MCPToolset` shape).
- [`examples/mcp_bookshop.py`](../examples/mcp_bookshop.py): nine tools, two resources, 400 sales lines.
- [`bench/mcpfs_eval.py`](../bench/mcpfs_eval.py): five tasks; direct, `files` and `run` agents; answers checked
  against the server's own data.

## Calling: a read-write open, or `run()`

openai/mcpfs keeps the tree read-only and calls a tool by executing its script: the `mcpfs` helper opens the script
and passes arguments and results through ioctls (`APPEND`, `RUN`, `NEXT`) on that file descriptor, and "independent
opens have independent state". The `wb+` open is the same contract without exec or ioctl: Monty hands the host a
handle path for each open, so the host mints `/mcp/<server>/calls/<tool>/<n>` per open and keys the call on it.

It needs Monty 1.7.0 (`Path.write_bytes_at` and returned handle paths); text update modes (`r+`, `w+`) are still
rejected upstream ("update modes ('+') are not yet supported", `crates/monty-types/src/file_mode.rs`), so the mode is
binary. Monty reports no close, so the host keeps the last 1,024 calls.

| | `open(tool, 'wb+')` (default) | `run(path, **args)` |
| --- | --- | --- |
| API surface | only `open`; nothing to learn beyond the README | one host function |
| Arguments | JSON bytes, typed by the writer | Python kwargs |
| Result | `seek(0)`, read, `json.loads` | returned directly |
| Errors | `OSError` on the read | the tool's message as an exception |
| Concurrency | one call per open; concurrent calls never mix | none |
| Portability | the same code works against a FUSE mount whose driver calls on read | Monty-only |
| Side effects | a write tool looks like any file read in review | an explicit call |

## Pros

- **Context grows with use, not with the catalog.** Direct calling sends every tool schema on every request; the
  filesystem costs one tool definition, and the model reads only the help files it needs. Anthropic reports
  150,000 to 2,000 tokens for the same pattern
  ([Code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp)); Cloudflare calls it
  [Code Mode](https://blog.cloudflare.com/code-mode/).
- **Intermediate data stays in the sandbox.** A 400-row `list_sales` result is aggregated in code; the model sees the
  three rows it asked for. Direct calling puts the whole result into the conversation.
- **Fan-out and chaining in one step.** "Stock of every Le Guin title" is a loop in one `run_python` call instead of
  one model round trip per tool call.
- **Resources become reachable.** Pydantic AI does not expose MCP resources to the model
  ([docs](https://ai.pydantic.dev/mcp/client/#resources)); as files they are just read.
- **One audit point.** Every call goes through `run`, which records it (`McpFS.calls`), and the child sandbox has no
  network, files or env besides `/mcp`. MCP credentials stay on the host.

## Cons

- **Discovery costs round trips.** A one-call question (opening hours) needs list, read help, call: two or three
  model requests where direct calling needs one or two.
- **The model must write working code** in Monty's Python subset (no classes with inheritance, no third-party
  packages); errors are retries that cost tokens. How well this works depends on the model; see Evidence.
- **No schema enforcement at the call site.** Function calling lets the provider constrain arguments to the schema;
  `run(path, **args)` is free-form until the server validates it.
- **Side effects inside code are harder to review.** A write tool (`reserve_copy`) can be called in a loop; there is
  no per-call approval like a deferred tool call, unless `run` grows one.
- **Not replayable across forks.** Child sandbox runs are not checkpointed: rolling back re-runs code and re-calls MCP
  tools, so non-idempotent tools fire again (the same caveat as `run_python` today).
- **Stale catalog.** Like mcpfs, names and schemas are fixed at mount time; a server's `list_changed` needs a remount.

## Evidence

See [`bench/results/results.md`](../bench/results/results.md) and the per-run transcripts next to it.
