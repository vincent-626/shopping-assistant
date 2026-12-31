"""The two tools the assistant can call."""

import json
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..search.service import Search, SearchError


class SearchProducts(BaseModel):
    """Search the catalogue. Returns up to 8 products, best match first, with id, title, brand and colour.

    Write the query as a shopper would type it into a shop's search box: the product type and the features
    that matter, without filler words. Results can include poor matches, so check them before recommending.
    To compare different kinds of product, call this once for each kind.
    """

    model_config = ConfigDict(extra="forbid")
    query: str = Field(description="For example: waterproof hiking boots women wide")
    brand: str | None = Field(description="Only if the shopper asked for this brand, otherwise null")
    color: str | None = Field(
        description="Only if the shopper insists on this colour, otherwise null. "
        "A third of products have no colour listed and this filter hides them."
    )


class ProductDetails(BaseModel):
    """Get the full description and feature list for up to 5 products from the search results.

    Use this before you state anything about a product that its title does not say.
    """

    model_config = ConfigDict(extra="forbid")
    product_ids: list[str] = Field(description="Product ids exactly as the search returned them")


TOOLS = {"search_products": SearchProducts, "product_details": ProductDetails}


def definitions() -> list[dict]:
    """Tool definitions for the Responses API. `strict` makes the arguments always match the schema."""
    out = []
    for name, model in TOOLS.items():
        schema = model.model_json_schema()
        description = schema.pop("description")
        out.append({"type": "function", "name": name, "description": description, "strict": True, "parameters": schema})
    return out


class Toolbox:
    """Runs tool calls and remembers every product the assistant has seen in this conversation."""

    def __init__(self, search: Search):
        self.search = search
        self.seen: dict[str, dict] = {}

    def _search_products(self, args: SearchProducts) -> list[dict]:
        return self.search.search(args.query, args.brand, args.color)

    def _product_details(self, args: ProductDetails) -> list[dict]:
        return self.search.details(args.product_ids[:5])

    def run(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Returns (result text, is_error)."""
        handlers: dict[str, Callable] = {
            "search_products": self._search_products,
            "product_details": self._product_details,
        }
        if name not in handlers:
            return f"There is no tool called {name}.", True
        try:
            products = handlers[name](TOOLS[name].model_validate(arguments))
        except (SearchError, ValidationError) as e:
            return str(e), True
        for p in products:
            self.seen[p["product_id"]] = self.seen.get(p["product_id"], {}) | p
        return json.dumps(products, ensure_ascii=False) if products else "No products found.", False
