"""A model client that replays prepared responses, so the tests need no network."""

from types import SimpleNamespace as NS


def text(reply: str, stop: str = "end_turn"):
    return NS(
        model="fake",
        stop_reason=stop,
        usage=NS(input_tokens=10, output_tokens=5),
        content=[NS(type="text", text=reply)],
    )


def call(name: str, stop: str = "tool_use", **arguments):
    block = NS(type="tool_use", id="call-1", name=name, input=arguments)
    return NS(model="fake", stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5), content=[block])


class FakeClient:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **request):
        self.requests.append(request | {"messages": list(request["messages"])})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeSearch:
    products = [{"product_id": "B000000001", "title": "Red Shoe", "brand": "Acme"}]

    def search(self, query, brand=None, color=None):
        return self.products

    def details(self, product_ids):
        return [p for p in self.products if p["product_id"] in product_ids]
