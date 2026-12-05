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
| `/mcp/<server>/results/<name>`                         | (stdout of the script)             | JSON result of the tool's last call |

Monty has no `exec`, so calling is a write: `Path(tool).write_text(json.dumps(args))` blocks until the tool returns
(a tool error raises `OSError` with its message) and the result appears at `results/<name>`. `open(tool, 'w')` works
too. `--mcp-calls run` swaps this for a host function, `run(path, **args)`, that returns the result. As in mcpfs, discovery runs once per mount, everything is
read-only, `structuredContent` is preferred over the content blocks, and a single text block comes back as a string.
Not ported: skills, `search`, xattrs, multi-server merged views, the resource cache and subscriptions.

Code:

- [`mcpfs.py`](../mcpfs.py): `McpFS`, the `os=` handler over an in-memory `OSAccess` tree of help and result files,
  plus `run`.
  MCP clients live on their own thread and event loop, so the sandbox calls them synchronously.
- [`host.py`](../host.py): `Sandbox(mcp={'name': 'stdio:...' | 'https://...'})` / `--mcp NAME=SPEC`. The mount and
  `run` reach only `run_python` child sandboxes; `host.mcp_tools()`/`host.mcp_call()` serve the direct baseline.
- [`examples/mcpfs_agent.py`](../examples/mcpfs_agent.py): one tool, `run_python`; MCP is only reachable as files.
- [`examples/mcp_direct_agent.py`](../examples/mcp_direct_agent.py): every MCP tool as a function tool (the usual
  Pydantic AI `MCPToolset` shape).
- [`examples/mcp_bookshop.py`](../examples/mcp_bookshop.py): nine tools, two resources, 400 sales lines.
- [`bench/mcpfs_eval.py`](../bench/mcpfs_eval.py): five tasks; direct, `files` and `run` agents; answers checked
  against the server's own data.

## Calling: write a file, or `run()`

openai/mcpfs keeps the tree read-only and calls a tool by executing its script; the helper passes arguments and reads
the result through ioctls on its own open file descriptor, so "independent opens have independent state". Monty has
no exec or ioctl, which leaves two shapes:

| | write the tool file (default) | `run(path, **args)` |
| --- | --- | --- |
| API surface | only `pathlib`/`open`; nothing to learn beyond the README | one host function |
| Arguments | JSON text, typed by the writer | Python kwargs |
| Result | a second read plus `json.loads` | returned directly |
| Errors | `OSError` on the write | the tool's message as an exception |
| Concurrency | `results/<name>` is the last call's: two calls of one tool in `asyncio.gather` race | none |
| Portability | the same code works against a real FUSE mount with a write-to-call driver | Monty-only |
| Side effects | a write tool looks like any file write in review | an explicit call |

The file shape is the more honest "filesystem as API" and needs no Monty-specific function; its costs are the extra
read and the shared last-result file. A per-call result (`results/<name>/<n>`, or reading back through the same open
handle as mcpfs does with its fd) would remove the race, at the price of a less obvious API.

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
