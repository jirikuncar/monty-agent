from pydantic_ai_lite import Agent

from host import mcp_call, mcp_tools

agent = Agent(instructions='Answer with the tools. Answer briefly.')


def bind(name):
    async def call(**arguments):
        return await mcp_call(name, arguments)

    return call


for definition in mcp_tools():
    name = definition['name']
    agent.tool_plain(
        bind(name), name=name, description=definition['description'], schema=definition['parameters_json_schema']
    )
