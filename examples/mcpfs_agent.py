from pydantic_ai_lite import Agent

from host import run_python

agent = Agent(
    instructions=(
        'You work by writing Python and running it with `run_python`; its last expression is returned and `print` '
        'output is captured. MCP servers are mounted read-only at /mcp: start with /mcp/README.md, list directories '
        'with pathlib, read a tool file for its arguments and result schema, and call tools inside your code with '
        '`run(path, **arguments)`. Do the filtering, joins and arithmetic in code and return only what the answer '
        'needs. Monty runs a subset of Python: no third-party packages, classes without inheritance. Answer briefly.'
    ),
)


@agent.tool_plain(
    name='run_python', description='Run Python in a sandbox with /mcp mounted and `run(path, **arguments)` defined.'
)
async def run_python_tool(code: str) -> dict:
    return await run_python(code)
