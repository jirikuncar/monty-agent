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


def run_code(code: str, mcp_calls: str = 'files') -> dict:
    model = scripted(('run_python', {'code': code}))
    (result,) = json.loads(run(EXAMPLES / 'mcpfs_agent.py', prompt='go', model=model, mcp=MCP, mcp_calls=mcp_calls))
    return result


LISTING = """
from pathlib import Path
root = Path('/mcp/bookshop')
tools = sorted([p.name for p in (root / 'tools').iterdir()])
help = (root / 'tools' / 'get_stock').read_text()
policy = (root / 'resources' / 'shop' / 'policies' / 'returns.md').read_text()
"""


def test_tools_are_called_by_writing_their_files():
    code = (
        LISTING
        + """
import json
tool = root / 'tools' / 'get_stock'
tool.write_text(json.dumps({'sku': 'BK-001'}))
stock = json.loads((root / 'results' / 'get_stock').read_text())
with open('/mcp/bookshop/tools/get_opening_hours', 'w') as f:
    f.write('{"store_id": "BRN"}')
hours = json.loads(Path('/mcp/bookshop/results/get_opening_hours').read_text())
[tools, help, policy, stock, hours, tool.read_text() == help, sorted([p.name for p in (root / 'results').iterdir()])]
"""
    )
    tools, help, policy, stock, hours, unchanged, results = eval(run_code(code)['output'])
    assert 'get_stock' in tools and 'list_sales' in tools
    assert "Path('/mcp/bookshop/tools/get_stock').write_text(json.dumps(arguments))" in help and '"sku"' in help
    assert policy.startswith('# Returns')
    assert set(stock) == {'PRG', 'BRN', 'VIE'}
    assert hours.startswith('Mon-Sat')
    assert unchanged
    assert results == ['get_opening_hours', 'get_stock']


def test_tools_are_called_with_run():
    code = (
        LISTING
        + """
stock = run('/mcp/bookshop/tools/get_stock', sku='BK-001')
hours = run('/mcp/bookshop/tools/get_opening_hours', {'store_id': 'BRN'})
[help, stock, hours]
"""
    )
    help, stock, hours = eval(run_code(code, 'run')['output'])
    assert "run('/mcp/bookshop/tools/get_stock'" in help
    assert set(stock) == {'PRG', 'BRN', 'VIE'}
    assert hours.startswith('Mon-Sat')


@pytest.mark.parametrize(
    'code, mcp_calls, error',
    [
        ("from pathlib import Path\nPath('/mcp/README.md').write_text('x')", 'files', 'PermissionError'),
        (
            'from pathlib import Path\nPath(\'/mcp/bookshop/tools/get_book\').write_text(\'{"sku": "nope"}\')',
            'files',
            "OSError: Error executing tool get_book: unknown sku 'nope'",
        ),
        ("from pathlib import Path\nPath('/mcp/bookshop/tools/get_book').write_text('[1]')", 'files', 'JSON object'),
        ("from pathlib import Path\nPath('/mcp/bookshop/results/get_book').read_text()", 'files', 'FileNotFoundError'),
        ("from pathlib import Path\nPath('/mcp/bookshop/tools/get_book').write_text('{}')", 'run', 'PermissionError'),
        ("run('/mcp/bookshop/tools/get_book', sku='nope')", 'run', "unknown sku 'nope'"),
        ("run('/mcp/bookshop/README.md')", 'run', 'FileNotFoundError'),
        ("run('/mcp/bookshop/tools/get_book')", 'files', 'NameError'),
    ],
)
def test_mount_is_read_only_and_errors_raise(code: str, mcp_calls: str, error: str):
    assert error in run_code(code, mcp_calls)['error']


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
