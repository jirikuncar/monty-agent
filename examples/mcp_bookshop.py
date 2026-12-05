"""A small bookshop MCP server (stdio) for the mcpfs demo: three stores, a catalog, stock and a month of sales."""

import random
from datetime import date, timedelta

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer(
    'bookshop', log_level='CRITICAL', instructions='Catalog, stock and sales of a three-store bookshop. Prices in EUR.'
)

STORES = {
    'PRG': {'city': 'Prague', 'address': 'Vodickova 32', 'hours': 'Mon-Sat 9:00-20:00, Sun 10:00-18:00'},
    'BRN': {'city': 'Brno', 'address': 'Ceska 11', 'hours': 'Mon-Sat 9:00-19:00, closed Sun'},
    'VIE': {'city': 'Vienna', 'address': 'Mariahilfer Strasse 47', 'hours': 'Mon-Fri 9:00-19:00, Sat 9:00-18:00'},
}
BOOKS = [
    ('BK-001', 'A Wizard of Earthsea', 'Ursula K. Le Guin', 1968, 12.90, 'fantasy'),
    ('BK-002', 'The Left Hand of Darkness', 'Ursula K. Le Guin', 1969, 14.50, 'science fiction'),
    ('BK-003', 'The Dispossessed', 'Ursula K. Le Guin', 1974, 14.50, 'science fiction'),
    ('BK-004', 'The Lathe of Heaven', 'Ursula K. Le Guin', 1971, 11.90, 'science fiction'),
    ('BK-005', 'Dune', 'Frank Herbert', 1965, 16.00, 'science fiction'),
    ('BK-006', 'Foundation', 'Isaac Asimov', 1951, 11.50, 'science fiction'),
    ('BK-007', 'Neuromancer', 'William Gibson', 1984, 13.20, 'science fiction'),
    ('BK-008', 'The Master and Margarita', 'Mikhail Bulgakov', 1967, 15.90, 'classic'),
    ('BK-009', 'The Trial', 'Franz Kafka', 1925, 9.90, 'classic'),
    ('BK-010', 'The Castle', 'Franz Kafka', 1926, 10.90, 'classic'),
    ('BK-011', 'The Good Soldier Svejk', 'Jaroslav Hasek', 1923, 17.50, 'classic'),
    ('BK-012', 'The Unbearable Lightness of Being', 'Milan Kundera', 1984, 13.90, 'classic'),
    ('BK-013', 'War with the Newts', 'Karel Capek', 1936, 12.40, 'science fiction'),
    ('BK-014', 'R.U.R.', 'Karel Capek', 1920, 8.90, 'science fiction'),
    ('BK-015', 'Solaris', 'Stanislaw Lem', 1961, 13.50, 'science fiction'),
    ('BK-016', 'The Cyberiad', 'Stanislaw Lem', 1965, 14.20, 'science fiction'),
    ('BK-017', 'Piranesi', 'Susanna Clarke', 2020, 15.40, 'fantasy'),
    ('BK-018', 'The Name of the Rose', 'Umberto Eco', 1980, 16.80, 'classic'),
]
BY_SKU = {b[0]: b for b in BOOKS}
RATES = {'EUR': 1.0, 'CZK': 24.3, 'USD': 1.08, 'GBP': 0.85}

rng = random.Random(2026)
STOCK = {sku: {s: rng.randint(0, 14) for s in STORES} for sku in BY_SKU}
SALES = [
    {
        'date': (date(2026, 11, 1) + timedelta(days=rng.randrange(30))).isoformat(),
        'sku': (sku := rng.choice(list(BY_SKU))),
        'store_id': rng.choice(list(STORES)),
        'qty': rng.choice([1, 1, 1, 2, 3]),
        'unit_price': BY_SKU[sku][4],
    }
    for _ in range(400)
]
RESERVATIONS: list[dict] = []


def book(sku: str) -> dict:
    if sku not in BY_SKU:
        raise ToolError(f'unknown sku {sku!r}')
    sku, title, author, year, price, genre = BY_SKU[sku]
    return {'sku': sku, 'title': title, 'author': author, 'year': year, 'price_eur': price, 'genre': genre}


def store(store_id: str) -> dict:
    if store_id not in STORES:
        raise ToolError(f'unknown store {store_id!r}; known: {", ".join(STORES)}')
    return STORES[store_id]


@server.tool()
def list_stores() -> list[dict]:
    """List the bookshop's stores: id, city and address."""
    return [{'store_id': k, 'city': v['city'], 'address': v['address']} for k, v in STORES.items()]


@server.tool()
def get_opening_hours(store_id: str) -> str:
    """Opening hours of one store."""
    return store(store_id)['hours']


@server.tool()
def search_books(query: str = '', author: str | None = None, genre: str | None = None) -> list[dict]:
    """Search the catalog by a case-insensitive substring of the title, optionally filtered by author or genre."""
    found = [book(sku) for sku in BY_SKU]
    found = [b for b in found if query.lower() in b['title'].lower()]
    if author:
        found = [b for b in found if author.lower() in b['author'].lower()]
    if genre:
        found = [b for b in found if genre.lower() == b['genre']]
    return found


@server.tool()
def get_book(sku: str) -> dict:
    """One book by SKU: title, author, year, price in EUR and genre."""
    return book(sku)


@server.tool()
def get_stock(sku: str) -> dict[str, int]:
    """Copies of one book in stock, per store id."""
    book(sku)
    return STOCK[sku]


@server.tool()
def list_sales(month: str, store_id: str | None = None) -> list[dict]:
    """Every sold line of a month (YYYY-MM): date, sku, store_id, qty, unit_price in EUR. Large: hundreds of rows."""
    return [s for s in SALES if s['date'].startswith(month) and (store_id is None or s['store_id'] == store_id)]


@server.tool()
def get_exchange_rate(currency: str) -> float:
    """Units of `currency` per 1 EUR (CZK, USD, GBP)."""
    if currency.upper() not in RATES:
        raise ToolError(f'unknown currency {currency!r}; known: {", ".join(RATES)}')
    return RATES[currency.upper()]


@server.tool()
def recommend(sku: str, limit: int = 3) -> list[dict]:
    """Books similar to `sku`: same author first, then same genre."""
    base = book(sku)
    others = [book(s) for s in BY_SKU if s != sku]
    others.sort(key=lambda b: (b['author'] != base['author'], b['genre'] != base['genre'], b['sku']))
    return others[:limit]


@server.tool()
def reserve_copy(sku: str, store_id: str, customer: str) -> dict:
    """Hold one copy for a customer for 3 days; fails when the store has none in stock."""
    book(sku), store(store_id)
    if STOCK[sku][store_id] < 1:
        raise ToolError(f'{sku} is out of stock in {store_id}')
    STOCK[sku][store_id] -= 1
    reservation = {'id': f'R{len(RESERVATIONS) + 1:04d}', 'sku': sku, 'store_id': store_id, 'customer': customer}
    RESERVATIONS.append(reservation)
    return reservation


@server.resource('shop://policies/returns.md', mime_type='text/markdown', description='Returns and refunds policy')
def returns_policy() -> str:
    return (
        '# Returns\n\nBooks in resalable condition can be returned to any store within 30 days with a receipt, '
        'for a refund to the original payment method. Reserved copies not collected within 3 days go back on sale.\n'
    )


@server.resource('shop://policies/shipping.md', mime_type='text/markdown', description='Shipping zones and prices')
def shipping_policy() -> str:
    return (
        '# Shipping\n\n| Zone | Price | Days |\n| --- | --- | --- |\n| Czechia | 3.50 EUR | 1-2 |\n'
        '| Austria, Slovakia | 5.90 EUR | 2-3 |\n| Rest of EU | 8.90 EUR | 3-6 |\n\nFree from 50 EUR.\n'
    )


if __name__ == '__main__':
    server.run()
