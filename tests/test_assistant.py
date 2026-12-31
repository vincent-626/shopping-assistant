import pytest
from fakes import FakeClient, FakeSearch, call, text

from shopping_assistant.agent.assistant import MAX_STEPS, Assistant
from shopping_assistant.agent.tools import Toolbox, definitions

SEARCH = {"query": "red shoes", "brand": None, "color": None}


def assistant(*responses):
    return Assistant(Toolbox(FakeSearch()), FakeClient(*responses))


def test_search_then_recommend():
    a = assistant(call("search_products", **SEARCH), text("Try the Red Shoe [[B000000001]]."))
    turn = a.send("red shoes please")
    assert turn.status == "ok" and turn.products == ["B000000001"] and turn.unknown_products == []
    assert [s["tool"] for s in turn.steps] == ["search_products"]
    assert [m["role"] for m in a.messages] == ["user", "assistant", "user", "assistant"]


def test_product_no_tool_returned_is_flagged():
    turn = assistant(text("Buy [[B999999999]].")).send("shoes")
    assert turn.products == [] and turn.unknown_products == ["B999999999"]


def test_history_is_only_appended_to():
    a = assistant(call("search_products", **SEARCH), text("One"), text("Two"))
    a.send("first")
    a.send("second")
    first, second, third = (r["messages"] for r in a.client.requests)
    assert second[: len(first)] == first and third[: len(second)] == second


@pytest.mark.parametrize(
    "stop, status",
    [("refusal", "refused"), ("max_tokens", "truncated"), ("schema_enforcement_failed", "schema_failed")],
)
def test_tool_calls_run_only_after_a_clean_stop(stop, status):
    a = assistant(call("search_products", stop=stop, **SEARCH))
    turn = a.send("red shoes")
    assert turn.status == status and turn.steps == [] and turn.reply and a.messages == []


def test_loop_is_bounded():
    a = assistant(*[call("search_products", **SEARCH)] * MAX_STEPS)
    assert a.send("red shoes").status == "too_many_steps" and a.messages == []


def test_failed_request_leaves_no_half_turn():
    a = assistant(call("search_products", **SEARCH), RuntimeError("down"), text("Hello"))
    with pytest.raises(RuntimeError):
        a.send("red shoes")
    assert a.messages == [] and a.send("hi").reply == "Hello"


def test_bad_arguments_become_a_tool_error():
    output, is_error = Toolbox(FakeSearch()).run("search_products", {"q": "x"})
    assert is_error and "query" in output


def test_tool_schemas_fit_strict_mode():
    for tool in definitions():
        schema = tool["input_schema"]
        assert tool["strict"] and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
