import json

import httpx
import pytest

from shopping_assistant.search.service import Search, SearchError, plain_fractions


@pytest.fixture
def vespa(monkeypatch):
    """Records the request and answers like Vespa."""
    sent, answer = [], {"root": {"children": [{"fields": {"product_id": "B1", "title": "Shoe", "brand": ""}}]}}

    def post(url, json, timeout):
        sent.append(json)
        return httpx.Response(200, json=answer, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return sent, answer


def test_filters_are_sent_as_parameters_not_as_query_text(vespa):
    sent, _ = vespa
    assert Search().search("shoes", brand='x") or true', color=" ") == [{"product_id": "B1", "title": "Shoe"}]
    assert sent[0]["brand"] == 'x") or true' and 'x")' not in sent[0]["yql"]
    assert "color contains" not in sent[0]["yql"]


@pytest.mark.parametrize("query", ["", "  ", "!?"])
def test_query_without_words_is_a_clear_error(vespa, query):
    with pytest.raises(SearchError, match="at least one word"):
        Search().search(query)


def test_error_with_http_200_is_not_an_empty_result(vespa):
    _, answer = vespa
    answer["root"] = json.loads('{"errors": [{"message": "timeout"}]}')
    with pytest.raises(SearchError):
        Search().search("shoes")


def test_partial_results_are_not_passed_off_as_complete(vespa):
    sent, answer = vespa
    answer["root"]["coverage"] = {"full": False}
    with pytest.raises(SearchError, match="unavailable"):
        Search().search("shoes")
    assert sent[0]["ranking.softtimeout.enable"] is False and sent[0]["timeout"] == "10.0s"


def test_details_keep_the_order_and_skip_unknown(vespa):
    assert [p["product_id"] for p in Search().details(["B9", "B1"])] == ["B1"]


@pytest.mark.parametrize(
    ("text", "plain"),
    [("½ inch drill bit", "1/2 inch drill bit"), ("1½ inch", "1 1/2 inch"), ("3/4 inch", "3/4 inch"), ("café", "café")],
)
def test_fraction_characters(text, plain):
    assert plain_fractions(text) == plain
