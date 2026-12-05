import json
import sys
from pathlib import Path

import pytest

pytest.importorskip('mcp')

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from host import run

EXAMPLES = Path(__file__).parents[1] / 'examples'
MCP = {'bookshop': f'stdio:{sys.executable} {EXAMPLES / "mcp_bookshop.py"}'}


def scripted(*calls: tuple[str, dict]) -> FunctionModel:
    """Make `calls` in order, then answer with every tool return as JSON."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p.content for m in messages for p in m.parts if p.part_kind == 'tool-return']
        if len(returns) < len(calls):
            return ModelResponse(parts=[ToolCallPart(*calls[len(returns)])])
        return ModelResponse(parts=[TextPart(json.dumps(returns))])

    return FunctionModel(respond)


def test_tools_and_resources_are_files():
    code = """
from pathlib import Path
root = Path('/mcp/bookshop')
tools = sorted([p.name for p in (root / 'tools').iterdir()])
help = (root / 'tools' / 'get_stock').read_text()
policy = (root / 'resources' / 'shop' / 'policies' / 'returns.md').read_text()
stock = run('/mcp/bookshop/tools/get_stock', sku='BK-001')
hours = run('/mcp/bookshop/tools/get_opening_hours', {'store_id': 'BRN'})
[tools, help, policy, stock, hours]
"""
    model = scripted(('run_python', {'code': code}))
    (result,) = json.loads(run(EXAMPLES / 'mcpfs_agent.py', prompt='go', model=model, mcp=MCP))
    tools, help, policy, stock, hours = eval(result['output'])
    assert 'get_stock' in tools and 'list_sales' in tools
    assert "run('/mcp/bookshop/tools/get_stock'" in help and '"sku"' in help
    assert policy.startswith('# Returns')
    assert set(stock) == {'PRG', 'BRN', 'VIE'}
    assert hours.startswith('Mon-Sat')


@pytest.mark.parametrize(
    'code, error',
    [
        ("from pathlib import Path\nPath('/mcp/README.md').write_text('x')", 'PermissionError'),
        ("run('/mcp/bookshop/tools/get_book', sku='nope')", "unknown sku 'nope'"),
        ("run('/mcp/bookshop/README.md')", 'FileNotFoundError'),
    ],
)
def test_mount_is_read_only_and_errors_raise(code: str, error: str):
    (result,) = json.loads(
        run(EXAMPLES / 'mcpfs_agent.py', prompt='go', model=scripted(('run_python', {'code': code})), mcp=MCP)
    )
    assert error in result['error']


def test_direct_agent_gets_mcp_tools_as_function_tools():
    seen = {}

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen['tools'] = {t.name: t.parameters_json_schema for t in info.function_tools}
        if not any(p.part_kind == 'tool-return' for m in messages for p in m.parts):
            return ModelResponse(parts=[ToolCallPart('get_stock', {'sku': 'BK-002'})])
        return ModelResponse(parts=[TextPart(json.dumps(messages[-1].parts[0].content))])

    stock = json.loads(run(EXAMPLES / 'mcp_direct_agent.py', prompt='go', model=FunctionModel(respond), mcp=MCP))
    assert set(stock) == {'PRG', 'BRN', 'VIE'}
    assert seen['tools']['get_stock']['required'] == ['sku']
    assert len(seen['tools']) == 9
