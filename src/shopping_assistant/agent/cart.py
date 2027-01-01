"""The shopping cart. The assistant and the page change it, but only the page can order."""

from collections.abc import Iterable

MAX_QUANTITY = 10
MAX_PRODUCTS = 20
# Without product titles: they come from sellers, and the model trusts notes more than tool results.
CART_CHANGED = (
    "The cart is not as you last saw it, because the shopper used the page or an earlier chat. "
    "Call view_cart before you say anything about it."
)


class CartError(Exception):
    """The message is shown to the model or the shopper."""


class Cart:
    def __init__(self, lines: Iterable[dict] = ()):
        self._lines = {line["product_id"]: dict(line) for line in lines}

    def lines(self) -> list[dict]:
        return [dict(line) for line in self._lines.values()]

    def set(self, product: dict, quantity: int):
        """Set how many of a product are wanted. Setting, not adding, makes a repeated call harmless."""
        product_id = product["product_id"]
        if not 0 <= quantity <= MAX_QUANTITY:
            raise CartError(f"The quantity must be between 0 and {MAX_QUANTITY}. The cart was not changed.")
        if quantity == 0:
            if self._lines.pop(product_id, None) is None:
                raise CartError("That product is not in the cart. The cart was not changed.")
            return
        if product_id not in self._lines and len(self._lines) >= MAX_PRODUCTS:
            raise CartError(f"The cart is full, at {MAX_PRODUCTS} different products. The cart was not changed.")
        kept = {k: product.get(k) for k in ("product_id", "title", "brand", "color")}
        self._lines[product_id] = kept | {"quantity": quantity}
