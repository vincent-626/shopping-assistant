import pytest
from fakes import FakeClient, FakeSearch, call, refusal, text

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
    assert [m.get("type", "user") for m in a.messages] == ["user", "function_call", "function_call_output", "message"]


def test_mistyped_product_id_is_corrected_before_the_shopper_sees_it():
    a = assistant(
        call("search_products", **SEARCH), text("Try [[B999999999]]."), text("Try [[B000000001]]."), text("Sure")
    )
    turn = a.send("red shoes please")
    assert turn.reply == "Try [[B000000001]]." and turn.products == ["B000000001"]
    assert turn.corrected == ["B999999999"] and turn.unknown_products == []
    assert "B999999999" in a.client.requests[2]["input"][-1]["content"]
    a.send("thanks")
    assert a.client.requests[3]["input"][: len(a.client.requests[2]["input"])] == a.client.requests[2]["input"]


def test_product_that_is_still_unknown_is_flagged():
    turn = assistant(text("Buy [[B999999999]]."), text("Buy [[B999999999]].")).send("shoes")
    assert turn.products == [] and turn.unknown_products == ["B999999999"]


def test_history_is_only_appended_to():
    a = assistant(call("search_products", **SEARCH), text("One"), text("Two"))
    a.send("first")
    a.send("second")
    first, second, third = (r["input"] for r in a.client.requests)
    assert second[: len(first)] == first and third[: len(second)] == second


@pytest.mark.parametrize("reason, status", [("content_filter", "refused"), ("max_output_tokens", "truncated")])
def test_tool_calls_run_only_after_a_clean_stop(reason, status):
    a = assistant(call("search_products", stopped_by=reason, **SEARCH))
    turn = a.send("red shoes")
    assert turn.status == status and turn.steps == [] and turn.reply and a.messages == []


def test_refusal_gets_a_polite_reply_and_leaves_no_history():
    a = assistant(refusal())
    turn = a.send("something bad")
    assert turn.status == "refused" and "can't help" in turn.reply and a.messages == []


def test_broken_arguments_are_reported_to_the_model():
    broken = call("search_products")
    broken.output[0].arguments = '{"query": '
    a = assistant(broken, text("Sorry"))
    turn = a.send("red shoes")
    assert turn.steps[0]["error"] and a.messages[2]["output"].startswith("Error: ")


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
        schema = tool["parameters"]
        assert tool["strict"] and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
