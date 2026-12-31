"""The conversations to test: scripted ones, and shoppers built from ESCI queries."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from ...esci import catalogue, judgements

SCRIPTED = Path(__file__).with_name("scripted.json")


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


def scripted() -> list[Case]:
    rows = json.loads(SCRIPTED.read_text())
    return [Case(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}) for row in rows]


def simulated(count: int = 30, split: str = "dev") -> list[Case]:
    """Shoppers whose hidden need is a real ESCI query with at least 5 Exact products."""
    df = judgements(split).join(catalogue().select("product_id", "title"), on="product_id")
    out = []
    for (qid, query), rows in df.sort("query_id", "product_id").group_by("query_id", "query", maintain_order=True):
        labels = dict(zip(rows["product_id"], rows["gain"], strict=True))
        exact = [t for t, g in zip(rows["title"], rows["gain"], strict=True) if g == 100]
        if len(exact) >= 5 and len(query.split()) >= 3:
            out.append(Case(f"esci-{qid}", need=query, examples=tuple(exact[:3]), labels=labels, search=True))
    step = len(out) / count
    return [out[int(i * step)] for i in range(count)]  # evenly spread, always the same ones
