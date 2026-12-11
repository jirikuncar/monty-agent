"""Same tasks, same MCP server, three agents: MCP tools as function tools, or mounted at /mcp for code to call by
writing to the tool file (`files`) or with `run(path, **args)`.

uv run --extra mcpfs bench/mcpfs_eval.py --model anthropic:claude-sonnet-5-5 --out bench/results
"""

import argparse
import asyncio
import importlib.util
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from host import Sandbox

ROOT = Path(__file__).parents[1]
SERVER = ROOT / 'examples' / 'mcp_bookshop.py'
MCPFS_AGENT = ROOT / 'examples' / 'mcpfs_agent.py'
AGENTS = {
    'direct': (ROOT / 'examples' / 'mcp_direct_agent.py', {}),
    'files': (MCPFS_AGENT, {'mcp_calls': 'files'}),
    'run': (MCPFS_AGENT, {'mcp_calls': 'run'}),
}


def load_server():
    spec = importlib.util.spec_from_file_location('mcp_bookshop', SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numbers(text: str) -> list[float]:
    return [float(n) for n in re.findall(r'\d+(?:\.\d+)?', re.sub(r'(?<=\d)[,   ](?=\d{3}\b)', '', text))]


def has_number(expected: float, tolerance: float) -> Callable[[str], bool]:
    return lambda text: any(abs(n - expected) <= tolerance for n in numbers(text))


@dataclass
class Task:
    name: str
    prompt: str
    check: Callable[[str], bool]
    expected: str


def tasks() -> list[Task]:
    shop = load_server()
    titles = {sku: b[1] for sku, b in shop.BY_SKU.items()}
    le_guin = [sku for sku, b in shop.BY_SKU.items() if b[2] == 'Ursula K. Le Guin']
    per_store = {s: sum(shop.STOCK[sku][s] for sku in le_guin) for s in shop.STORES}
    best_store = max(per_store, key=per_store.get)
    revenue: dict[str, float] = {}
    for line in shop.SALES:
        revenue[line['sku']] = revenue.get(line['sku'], 0) + line['qty'] * line['unit_price']
    top3 = sorted(revenue, key=revenue.get, reverse=True)[:3]
    prague = sum(s['qty'] * s['unit_price'] for s in shop.SALES if s['store_id'] == 'PRG')
    prague_czk = round(prague * shop.RATES['CZK'])

    def in_order(text: str) -> bool:
        found = [text.find(titles[sku]) for sku in top3]
        return -1 not in found and found == sorted(found)

    return [
        Task(
            'hours',
            'Is the Brno store open on Sunday?',
            lambda t: 'closed' in t.lower() or 'not open' in t.lower(),
            'closed',
        ),
        Task(
            'le_guin_stock',
            'Which store has the most copies of Ursula K. Le Guin books in stock, counting all her titles, and how '
            'many copies is that?',
            lambda t: shop.STORES[best_store]['city'] in t and has_number(per_store[best_store], 0)(t),
            f'{shop.STORES[best_store]["city"]}, {per_store[best_store]}',
        ),
        Task(
            'top_revenue',
            'Which 3 titles had the highest revenue in November 2026 across all stores? Give each revenue in EUR.',
            lambda t: in_order(t) and all(has_number(round(revenue[s], 2), 0.01)(t) for s in top3),
            '; '.join(f'{titles[s]} {revenue[s]:.2f}' for s in top3),
        ),
        Task(
            'prague_czk',
            "What was the Prague store's revenue in November 2026, in CZK rounded to whole crowns?",
            has_number(prague_czk, 1),
            str(prague_czk),
        ),
        Task('returns', 'How many days do I have to return a book?', has_number(30, 0), '30'),
    ]


async def run_one(agent: str, task: Task, model: str, out: Path | None) -> dict:
    script, options = AGENTS[agent]
    mcp = {'bookshop': f'stdio:{sys.executable} {SERVER}'}
    sandbox = Sandbox(model=model, mcp=mcp, agent_name=f'{agent}-{task.name}', **options)
    started = time.monotonic()
    async with sandbox.session() as session:
        await session.start(script)
        try:
            output, error = str(await session.send(task.prompt)), None
            usage = await session.usage()
            history = await session.history()
        except Exception as e:  # noqa: BLE001 - a failed run is a result
            output, error, usage, history = '', f'{type(e).__name__}: {e}', {}, []
        mcp_calls = list(session.mcp.calls)
    row = {
        'agent': agent,
        'task': task.name,
        'ok': error is None and task.check(output),
        'requests': usage.get('requests'),
        'input_tokens': usage.get('input_tokens'),
        'output_tokens': usage.get('output_tokens'),
        'mcp_calls': len(mcp_calls),
        'seconds': round(time.monotonic() - started, 1),
        'output': output,
        'expected': task.expected,
        'error': error,
    }
    if out:
        transcript = {'row': row, 'mcp_calls': mcp_calls, 'messages': history}
        (out / f'{agent}-{task.name}.json').write_text(json.dumps(transcript, indent=2, default=str))
    return row


def table(rows: list[dict]) -> str:
    columns = ['task', 'agent', 'ok', 'requests', 'input_tokens', 'output_tokens', 'mcp_calls', 'seconds']
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + ' --- |' * len(columns)]
    lines += ['| ' + ' | '.join(str(r[c]) for c in columns) + ' |' for r in rows]
    return '\n'.join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--task', action='append', help='only these tasks')
    parser.add_argument('--agent', action='append', choices=list(AGENTS), help='only these agents')
    parser.add_argument('--out', type=Path, help='directory for transcripts and results.md')
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in [t for t in tasks() if not args.task or t.name in args.task]:
        for agent in args.agent or list(AGENTS):
            row = await run_one(agent, task, args.model, args.out)
            print(json.dumps(row), file=sys.stderr)
            rows.append(row)
    report = f'Model: `{args.model}`\n\n{table(rows)}\n'
    print(report)
    if args.out:
        (args.out / 'results.md').write_text(report)


if __name__ == '__main__':
    asyncio.run(main())
