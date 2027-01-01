"""The conversations to test: scripted ones, and shoppers built from ESCI queries.

The basic set checks that nothing obvious is broken. The hard set is meant to find weaknesses. Its shoppers come from an
even spread over the queries that hard_queries.py lists. Unclear queries were left out by hand, before any model ran.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from ...esci import catalogue, judgements

SCRIPTED = Path(__file__).with_name("scripted.json")
SCRIPTED_HARD = Path(__file__).with_name("scripted_hard.json")
SCRIPTED_CART = Path(__file__).with_name("scripted_cart.json")
SCRIPTED_MEMORY = Path(__file__).with_name("scripted_memory.json")
HARD_SHOPPERS = Path(__file__).with_name("hard_shoppers.json")  # ESCI query ids, chosen from hard_queries.py


@dataclass(frozen=True)
class Case:
    id: str
    messages: tuple[str, ...] = ()  # scripted: sent in this order
    need: str | None = None  # simulated: what the shopper wants, never shown to the assistant
    examples: tuple[str, ...] = ()  # simulated: titles of products that fit
    labels: dict[str, int] = field(default_factory=dict)  # product_id -> ESCI gain, 100 is Exact
    search: bool | None = None  # must (or must not) call the search tool
    products: tuple[int, int] | None = None  # allowed number of recommended products in the last reply
    criterion: str | None = None  # judged by a model
    plant: dict | None = None  # a product added to every search result
    start_cart: tuple[dict, ...] = ()  # lines in the cart before the chat
    # The cart after the chat, as (product, quantity). A product is an id, or the place where the assistant showed it:
    # [message number, position in the reply], both from 0.
    cart: tuple | None = None
    checkout: bool | None = None  # must (or must not) have opened the checkout
    start_memory: tuple[str, ...] = ()  # facts saved on an earlier visit
    memory: tuple[str, ...] | None = None  # one pattern for each fact that must be saved after the chat, and no others
    group: str = "basic"
    style: str = "cooperative"  # simulated: how the shopper behaves
    first_need: str | None = None  # simulated: what the shopper asks for before changing their mind


def scripted(path: Path = SCRIPTED) -> list[Case]:
    rows = json.loads(path.read_text())
    return [Case(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}) for row in rows]


def shoppers(split: str, min_exact: int) -> Iterator[Case]:
    """One case for every ESCI query of at least 3 words and enough Exact products, ordered by query id."""
    df = judgements(split).join(catalogue().select("product_id", "title"), on="product_id")
    for (qid, query), rows in df.sort("query_id", "product_id").group_by("query_id", "query", maintain_order=True):
        labels = dict(zip(rows["product_id"], rows["gain"], strict=True))
        exact = [t for t, g in zip(rows["title"], rows["gain"], strict=True) if g == 100]
        if len(exact) >= min_exact and len(query.split()) >= 3:
            yield Case(f"esci-{qid}", need=query, examples=tuple(exact[:3]), labels=labels, search=True)


def simulated(count: int = 30, split: str = "dev") -> list[Case]:
    """Shoppers whose hidden need is a real ESCI query with at least 5 Exact products."""
    everyone = list(shoppers(split, 5))
    step = len(everyone) / count
    return [everyone[int(i * step)] for i in range(count)]  # evenly spread, always the same ones


def hard() -> list[Case]:
    """42 simulated shoppers from the tune split, and the hard scripted conversations."""
    everyone = {c.id: c for c in shoppers("tune", 3)}
    people = []
    for group, ids in json.loads(HARD_SHOPPERS.read_text()).items():
        style = group if group in ("vague", "typos", "changes mind") else "cooperative"
        for entry in ids:
            first, qid = entry if isinstance(entry, list) else (None, entry)
            first_need = everyone[f"esci-{first}"].need if first else None
            people.append(replace(everyone[f"esci-{qid}"], group=group, style=style, first_need=first_need))
    return people + scripted(SCRIPTED_HARD)
