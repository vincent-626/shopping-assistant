"""Product search as the assistant uses it: a query with optional filters in, product facts out."""

import logging
import unicodedata
from dataclasses import dataclass

import httpx

from .client import SYSTEMS, URL, inputs

log = logging.getLogger(__name__)

FACTS = ["product_id", "title", "brand", "color"]
DETAILS = [*FACTS, "bullets", "description"]


UNAVAILABLE = "The product search is unavailable right now."


class SearchError(Exception):
    """Search failed. The message is safe to show to the model."""


def has_words(text: str) -> bool:
    """Vespa rejects a query without any letter or digit."""
    return any(c.isalnum() for c in text)


def plain_fractions(text: str) -> str:
    """Write "1½" as "1 1/2". Vespa reads a fraction character as a broken number and rejects the query."""
    out = (unicodedata.normalize("NFKC", c) if unicodedata.category(c) == "No" else c for c in text)
    return "".join(f" {c}" if "\u2044" in c and len(c) > 1 else c for c in out).replace("\u2044", "/").strip()


@dataclass
class Search:
    system: str = "hybrid"
    url: str = URL
    timeout: float = 10.0  # seconds. Vespa's own default of 0.5 is too short while its data is still on disk

    def _query(self, body: dict) -> list[dict]:
        # By default Vespa answers with the matches it found so far when time runs out. That would look like
        # "no products found", so ask for all or nothing.
        body |= {"timeout": f"{self.timeout}s", "ranking.softtimeout.enable": False}
        try:
            r = httpx.post(self.url, json=body, timeout=self.timeout + 1)
            r.raise_for_status()
        except httpx.HTTPError as e:
            log.error("search failed: %s", e)
            raise SearchError(UNAVAILABLE) from e
        root = r.json()["root"]
        if root.get("errors") or not root.get("coverage", {}).get("full", True):
            log.error("search failed: %s", root.get("errors") or root["coverage"])
            raise SearchError(UNAVAILABLE)
        return [h["fields"] for h in root.get("children", [])]

    def search(self, query: str, brand: str | None = None, color: str | None = None, limit: int = 8) -> list[dict]:
        """Best products for a query. Filters keep products whose brand or colour field contains all the words."""
        if not has_words(query):
            raise SearchError("The search query needs at least one word.")
        where = f"({SYSTEMS[self.system]})"
        body = {
            "q": plain_fractions(query),
            "language": "en",
            "hits": limit,
            "ranking.profile": self.system,
            **inputs(self.system),
        }
        for field, value in (("brand", brand), ("color", color)):
            if value and has_words(value):
                where += f' and {field} contains ({{grammar.syntax:"none", grammar.composite:"and"}}text(@{field}))'
                body[field] = plain_fractions(value)
        body["yql"] = f"select {', '.join(FACTS)} from product where {where}"
        return [{k: h[k] for k in FACTS if h.get(k)} for h in self._query(body)]

    def details(self, product_ids: list[str]) -> list[dict]:
        """All stored facts for the given products, in the given order. Unknown ids are left out."""
        body = {
            "yql": f"select {', '.join(DETAILS)} from product where product_id in (@ids)",
            "ids": ",".join(product_ids),
            "hits": len(product_ids),
        }
        found = {h["product_id"]: {k: h[k] for k in DETAILS if h.get(k)} for h in self._query(body)}
        return [found[p] for p in product_ids if p in found]
