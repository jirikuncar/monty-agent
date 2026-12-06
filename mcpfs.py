"""MCP servers as a read-only filesystem in the sandbox, after openai/mcpfs.

    /mcp/README.md
    /mcp/<server>/tools/<tool>                          help: description, argument and result schemas
    /mcp/<server>/resources/<scheme>/<authority>/<path> resource contents, fetched on read

Monty cannot execute files. By default (`calls='files'`) each `open(tool, 'wb+')` is one call with state of its own,
like an mcpfs tool's file descriptor: write the JSON arguments, seek back, and the first read runs the tool and returns
its JSON result. With `calls='run'`, `run(path, **args)` returns the result instead. Discovery runs once per mount,
like mcpfs; resources are read lazily. The MCP clients live on a thread of their own, so the sandbox can call them
synchronously.
"""

import asyncio
import base64
import json
import shlex
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, Self
from urllib.parse import quote, urlsplit

from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent, TextResourceContents
from pydantic_monty import NOT_HANDLED, MemoryFile, MontyFileHandle, OSAccess, StatResult
from pydantic_monty.os_access import path_from_arg

ROOT = PurePosixPath('/mcp')
READS = ('Path.read_text', 'Path.read_bytes')
CALL_WRITES = ('Path.write_text', 'Path.write_bytes', 'Path.append_text', 'Path.append_bytes', 'Path.write_bytes_at')
OPEN_HANDLES = 1024
WRITES = (
    *CALL_WRITES,
    'Path.mkdir',
    'Path.unlink',
    'Path.rmdir',
    'Path.rename',
)
Calls = Literal['files', 'run']
README = """\
# /mcp

MCP servers mounted as files. Each `<server>/` directory has:

- `tools/<name>`: read it for the tool's description, arguments and result schema.
- `resources/<scheme>/<authority>/<path>`: read it for the resource's contents.
{calls}
Servers: {servers}
"""
CALLS: dict[Calls, str] = {
    'files': """
Call a tool by opening its file for reading and writing: write a JSON object of its arguments, seek back to the start
and read. The read runs the tool and returns its JSON result, or raises `OSError` with the tool's message. Each open
is one call, so calls never see each other's results:

    with open('/mcp/<server>/tools/<name>', 'wb+') as f:
        f.write(json.dumps({'arg': value}).encode())
        f.seek(0)
        result = json.loads(f.read())

Nothing else here is writable.
""",
    'run': """
Call a tool with `run('/mcp/<server>/tools/<name>', arg=value, ...)`, or pass one dict: `run(path, {'arg': value})`.
It returns the tool's result as Python data; a tool error raises. Everything here is read-only.
""",
}
USAGE: dict[Calls, str] = {
    'files': "Usage: open('{path}', 'wb+'): write JSON arguments, seek(0), read the JSON result",
    'run': "Usage: run('{path}', **arguments)",
}


def connect(spec: str) -> Client:
    """`stdio:<command line>`, or a Streamable HTTP URL."""
    if spec.startswith('stdio:'):
        command, *args = shlex.split(spec.removeprefix('stdio:'))
        return Client(StdioServerParameters(command=command, args=args))
    return Client(spec)


def resource_path(uri: str) -> PurePosixPath:
    """Scheme, authority and path segments, percent-encoded like mcpfs; queries are dropped."""
    parts = urlsplit(uri)
    segments = [parts.scheme or '~opaque', parts.netloc or '~empty']
    segments += [quote(s, safe='') or '~empty' for s in parts.path.strip('/').split('/') if s]
    return PurePosixPath(*segments)


def tool_help(path: PurePosixPath, tool: Any, calls: Calls) -> str:
    usage = USAGE[calls].format(path=path)
    lines = [tool.name, '', tool.description or '(no description)', '', usage, '']
    lines += ['Arguments (JSON schema):', json.dumps(tool.input_schema, indent=2)]
    if output := unwrapped_schema(tool.output_schema):
        lines += ['', 'Returns (JSON schema):', json.dumps(output, indent=2)]
    return '\n'.join(lines) + '\n'


def unwrapped_schema(schema: dict | None) -> dict | None:
    """MCP wraps a non-object result as `{"result": ...}`; `run` unwraps it, and so does the help."""
    if schema and set(schema.get('properties', {})) == {'result'}:
        return schema['properties']['result']
    return schema


def result_value(result: CallToolResult, wrapped: bool) -> Any:
    if result.is_error:
        raise RuntimeError(' '.join(c.text for c in result.content if isinstance(c, TextContent)) or 'tool error')
    if result.structured_content is not None:
        value = result.structured_content
        return value['result'] if wrapped and isinstance(value, dict) and set(value) == {'result'} else value
    texts = [c.text for c in result.content if isinstance(c, TextContent)]
    if len(texts) == len(result.content) == 1:
        return texts[0]
    return [c.model_dump(mode='json', exclude_none=True) for c in result.content]


@dataclass
class Call:
    """One `open(tool, 'wb+')`: the arguments written so far, then the result its first read fetched."""

    server: str
    tool: str
    arguments: bytearray = field(default_factory=bytearray)
    result: bytes | None = None


@dataclass
class Mounted:
    client: Client
    tools: dict[str, Any] = field(default_factory=dict)
    resources: dict[PurePosixPath, str] = field(default_factory=dict)


class McpFS:
    """The `os=` handler for `/mcp`, plus `run`, the host function that calls a tool by its path."""

    def __init__(self, servers: dict[str, str], calls: Calls = 'files'):
        self.specs = servers
        self.mode = calls
        self.servers: dict[str, Mounted] = {}
        self.calls: list[dict[str, Any]] = []
        self._open: dict[PurePosixPath, Call] = {}
        self._opened = 0
        self._fs: OSAccess | None = None
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name='mcpfs', daemon=True)
        self._stop = asyncio.Event()

    async def __aenter__(self) -> Self:
        self._thread.start()
        ready: Future[None] = Future()
        self._serving = asyncio.run_coroutine_threadsafe(self._serve(ready), self._loop)
        await asyncio.wrap_future(ready)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self._loop.call_soon_threadsafe(self._stop.set)
        await asyncio.wrap_future(self._serving)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()

    def _sync[T](self, coro: Coroutine[Any, Any, T]) -> T:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    async def _async[T](self, coro: Coroutine[Any, Any, T]) -> T:
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, self._loop))

    async def _serve(self, ready: Future[None]) -> None:
        """Own the clients for the mount's lifetime: anyio needs them closed by the task that opened them."""
        try:
            async with AsyncExitStack() as stack:
                await self._discover(stack)
                ready.set_result(None)
                await self._stop.wait()
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            raise

    async def _discover(self, stack: AsyncExitStack) -> None:
        readme = README.replace('{calls}', CALLS[self.mode]).replace('{servers}', ', '.join(self.specs))
        files = [MemoryFile(ROOT / 'README.md', readme, permissions=0o444)]
        for name, spec in self.specs.items():
            client = await stack.enter_async_context(connect(spec))
            mounted = self.servers[name] = Mounted(client)
            for tool in (await client.list_tools()).tools:
                path = ROOT / name / 'tools' / tool.name
                mounted.tools[tool.name] = tool
                files.append(MemoryFile(path, tool_help(path, tool, self.mode), permissions=0o555))
            if client.server_capabilities.resources:
                for resource in (await client.list_resources()).resources:
                    path = ROOT / name / 'resources' / resource_path(str(resource.uri))
                    mounted.resources[path] = str(resource.uri)
                    files.append(MemoryFile(path, '', permissions=0o444))
        self._fs = OSAccess(files)

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Every tool as a Pydantic AI `ToolDefinition` dict, named `<server>__<tool>` when more than one server."""
        definitions = []
        for server, mounted in self.servers.items():
            for tool in mounted.tools.values():
                name = tool.name if len(self.servers) == 1 else f'{server}__{tool.name}'
                definitions.append(
                    {'name': name, 'description': tool.description or '', 'parameters_json_schema': tool.input_schema}
                )
        return definitions

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Call by definition name, as `tool_definitions` lists it."""
        server, _, tool = name.rpartition('__') if len(self.servers) > 1 else (next(iter(self.servers)), '', name)
        return await self._async(self._call(server, tool, arguments or {}))

    def run(self, path: str, arguments: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        parts = PurePosixPath(path).relative_to(ROOT).parts if PurePosixPath(path).is_relative_to(ROOT) else ()
        if len(parts) != 3 or parts[1] != 'tools':
            raise FileNotFoundError(f'not a tool: {path}; tools are /mcp/<server>/tools/<name>')
        return self._sync(self._call(parts[0], parts[2], (arguments or {}) | kwargs))

    async def _call(self, server: str, name: str, arguments: dict[str, Any]) -> Any:
        mounted = self.servers.get(server)
        if mounted is None or name not in mounted.tools:
            raise FileNotFoundError(f'no tool {name!r} on server {server!r}')
        self.calls.append({'server': server, 'tool': name, 'arguments': arguments})
        result = await mounted.client.call_tool(name, arguments)
        return result_value(result, unwrapped_schema(mounted.tools[name].output_schema) is not None)

    def __call__(self, *, name: str, args: tuple, kwargs: dict | None = None, **_: Any) -> Any:
        target = path_from_arg(args[0]) if args else None
        if not isinstance(target, PurePosixPath) or not (target == ROOT or target.is_relative_to(ROOT)):
            return NOT_HANDLED
        if self.mode == 'files' and (call := self._open.get(target)):
            return self._handle_call(target, call, name, args)
        if self.mode == 'files' and name == 'open' and (tool := self._tool(target)):
            return self._open_call(target, *tool, args[1])
        if name in WRITES:
            hint = ": open it with 'wb+' to call it" if self.mode == 'files' and self._tool(target) else ''
            raise PermissionError(f'{target} is read-only{hint}')
        if name in READS and (uri := self._resource(target)):
            return self._sync(self._read_resource(target, uri, text=name == 'Path.read_text'))
        return self._fs(name=name, args=args, kwargs=kwargs or {}, is_async=False)

    def _tool(self, path: PurePosixPath) -> tuple[str, str] | None:
        parts = path.relative_to(ROOT).parts
        if len(parts) == 3 and parts[1] == 'tools' and parts[0] in self.servers:
            return parts[0], parts[2]
        return None

    def _open_call(self, path: PurePosixPath, server: str, tool: str, mode: str) -> MontyFileHandle:
        """A `+` open starts a call under a path of its own, which Monty passes back with every read and write."""
        if '+' not in mode:
            if 'r' in mode:
                return self._fs(name='open', args=(path, mode), kwargs={}, is_async=False)
            raise PermissionError(f"{path} is a tool: open it with 'wb+' to call it")
        self._opened += 1
        handle = path.parent.parent / 'calls' / tool / str(self._opened)
        self._open[handle] = Call(server, tool)
        while len(self._open) > OPEN_HANDLES:  # Monty reports no close
            del self._open[next(iter(self._open))]
        return MontyFileHandle(str(handle), mode)

    def _handle_call(self, path: PurePosixPath, call: Call, name: str, args: tuple) -> Any:
        if name in CALL_WRITES:
            if call.result is not None:
                raise PermissionError(f'{call.tool} has run; open the tool again for another call')
            data = args[-1].encode() if isinstance(args[-1], str) else args[-1]
            offset = args[1] if name == 'Path.write_bytes_at' else len(call.arguments)
            call.arguments[offset : offset + len(data)] = data
            return len(data)
        if name in READS:
            if call.result is None:
                call.result = json.dumps(self._run_call(path, call)).encode()
            return call.result.decode() if name == 'Path.read_text' else call.result
        if name == 'Path.stat':
            return StatResult.file_stat(len(call.result if call.result is not None else call.arguments), 0o600)
        if name in ('Path.exists', 'Path.is_file'):
            return True
        if name in ('Path.is_dir', 'Path.is_symlink'):
            return False
        raise PermissionError(f'{name} is not supported on a tool call')

    def _run_call(self, path: PurePosixPath, call: Call) -> Any:
        try:
            arguments = json.loads(call.arguments) if call.arguments.strip() else {}
        except json.JSONDecodeError as e:
            raise ValueError(f'write a JSON object of arguments to {call.tool}: {e}') from None
        if not isinstance(arguments, dict):
            raise TypeError(f'write a JSON object of arguments to {call.tool}, not {type(arguments).__name__}')
        try:
            return self._sync(self._call(call.server, call.tool, arguments))
        except RuntimeError as e:
            raise OSError(str(e)) from None

    def _resource(self, path: PurePosixPath) -> str | None:
        server = path.relative_to(ROOT).parts[0] if path != ROOT else None
        return self.servers[server].resources.get(path) if server in self.servers else None

    async def _read_resource(self, path: PurePosixPath, uri: str, text: bool) -> str | bytes:
        server = path.relative_to(ROOT).parts[0]
        contents = (await self.servers[server].client.read_resource(uri)).contents
        if len(contents) == 1:
            c = contents[0]
            data = c.text if isinstance(c, TextResourceContents) else base64.b64decode(c.blob)
        else:
            data = json.dumps([c.model_dump(mode='json', exclude_none=True) for c in contents])
        if text:
            return data if isinstance(data, str) else data.decode()
        return data.encode() if isinstance(data, str) else data
