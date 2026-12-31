"""Product search as the assistant uses it: a query with optional filters in, product facts out."""

from dataclasses import dataclass

import httpx

from .client import SYSTEMS, URL

FACTS = ["product_id", "title", "brand", "color"]
DETAILS = [*FACTS, "bullets", "description"]


class SearchError(Exception):
    """Search failed. The message is safe to show to the model."""


@dataclass
class Search:
    system: str = "hybrid"
    url: str = URL
    timeout: float = 15.0

    def _query(self, body: dict) -> list[dict]:
        try:
            r = httpx.post(self.url, json=body, timeout=self.timeout)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise SearchError(f"The product search is unavailable ({type(e).__name__}).") from e
        root = r.json()["root"]
        if root.get("errors"):
            raise SearchError("The product search returned an error.")
        return [h["fields"] for h in root.get("children", [])]

    def search(self, query: str, brand: str | None = None, color: str | None = None, limit: int = 8) -> list[dict]:
        """Best products for a query. Filters keep products whose brand or colour field contains all the words."""
        where = f"({SYSTEMS[self.system]})"
        body = {
            "q": query,
            "language": "en",
            "hits": limit,
            "ranking.profile": self.system,
            "input.query(e)": "embed(arctic, @q)",
        }
        for field, value in (("brand", brand), ("color", color)):
            if value and value.strip():
                where += f' and {field} contains ({{grammar:"all"}}text(@{field}))'
                body[field] = value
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
