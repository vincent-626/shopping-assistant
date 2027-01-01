"""A model client that replays prepared responses, so the tests need no network."""

import json
from types import SimpleNamespace as NS

from shopping_assistant.agent.fact_check import Claim, Report


class Item(NS):
    """One output item. Like the real ones, it can be turned into a dictionary for the history."""

    def model_dump(self, **_):
        return {k: v for k, v in vars(self).items() if k != "content"}


def response(item: Item, status: str = "completed", reason: str | None = None):
    usage = NS(input_tokens=10, output_tokens=5, input_tokens_details=NS(cached_tokens=0))
    return NS(model="fake", status=status, incomplete_details=reason and NS(reason=reason), usage=usage, output=[item])


def text(reply: str):
    return response(Item(type="message", role="assistant", content=[NS(type="output_text", text=reply)]))


def refusal():
    return response(Item(type="message", role="assistant", content=[NS(type="refusal", refusal="No.")]))


def call(name: str, stopped_by: str | None = None, **arguments):
    item = Item(type="function_call", call_id="call-1", name=name, arguments=json.dumps(arguments))
    return response(item, "incomplete" if stopped_by else "completed", stopped_by)


def claim(quote: str, verdict: str = "not stated", misleading: bool = True):
    return Claim(quote=quote, listing="Says nothing", verdict=verdict, misleading=misleading)


class FakeClient:
    """Answers with the given responses. `reports` are the results of the fact check, which finds nothing by default."""

    def __init__(self, *responses, reports=()):
        self.queue, self.requests, self.reports = list(responses), [], list(reports)
        self.responses = NS(create=self._create, parse=self._parse)

    def _parse(self, **request):
        report = self.reports.pop(0) if self.reports else []
        if isinstance(report, Exception):
            raise report
        return NS(output_parsed=Report(claims=report), usage=NS(cost=0.001))

    def _create(self, **request):
        self.requests.append(request | {"input": list(request["input"])})
        response = self.queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeSearch:
    products = [{"product_id": "B000000001", "title": "Red Shoe", "brand": "Acme"}]

    def search(self, query, brand=None, color=None):
        return self.products

    def details(self, product_ids):
        return [p for p in self.products if p["product_id"] in product_ids]
