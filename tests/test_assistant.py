import httpx2
import openai
import pytest
from fakes import FakeClient, FakeSearch, call, claim, refusal, text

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


def test_cart_is_set_not_added_to_and_reported():
    a = assistant(
        call("search_products", **SEARCH),
        call("set_cart_quantity", product_id="B000000001", quantity=2),
        call("set_cart_quantity", product_id="B000000001", quantity=2),
        call("open_checkout"),
        text("Please check your cart."),
    )
    turn = a.send("two red shoes, and check out")
    assert [(p["product_id"], p["quantity"]) for p in turn.cart] == [("B000000001", 2)]
    assert turn.checkout and not any(s["error"] for s in turn.steps)
    a.client.queue.append(text("Bye"))
    assert not a.send("thanks").checkout


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("set_cart_quantity", {"product_id": "B999999999", "quantity": 1}),  # never seen
        ("set_cart_quantity", {"product_id": "B000000001", "quantity": 500}),
        ("set_cart_quantity", {"product_id": "B000000001", "quantity": 0}),  # not in the cart
        ("open_checkout", {}),  # empty
    ],
)
def test_impossible_cart_changes_are_refused(tool, arguments):
    turn = assistant(call("search_products", **SEARCH), call(tool, **arguments), text("Sorry")).send("x")
    assert turn.steps[1]["error"] and turn.cart == [] and not turn.checkout


def test_failed_turn_undoes_the_cart_and_keeps_the_note():
    a = assistant(
        call("search_products", **SEARCH),
        call("set_cart_quantity", product_id="B000000001", quantity=1),
        call("remember", text="Likes red", replaces=None),
        RuntimeError("down"),
        text("Hi"),
    )
    a.note("Something happened")
    with pytest.raises(RuntimeError):
        a.send("one red shoe")
    assert a.toolbox.cart.lines() == a.toolbox.memory.facts() == a.messages == []
    a.send("hello")
    assert a.client.requests[-1]["input"][0] == {"role": "developer", "content": "Something happened"}
    assert a.notes == []


def test_the_assistant_has_no_tool_to_order():
    assert {d["name"] for d in definitions()} == {
        "search_products", "product_details", "set_cart_quantity", "view_cart", "open_checkout", "remember", "forget",
    }  # fmt: skip


def test_memory_is_saved_corrected_and_deleted():
    a = assistant(
        call("remember", text="Wears size 10", replaces=None),
        call("remember", text="Likes red", replaces=None),
        call("remember", text="Wears size 11", replaces=1),
        call("forget", fact_id=2),
        text("Done"),
    )
    assert a.send("...").memory == [{"id": 1, "text": "Wears size 11"}]


@pytest.mark.parametrize("secret", ["Card 4111 1111 1111 1111", "Card 4111-1111-1111-1111", "me@shop.example", ""])
def test_secrets_are_never_saved(secret):
    turn = assistant(call("remember", text=secret, replaces=None), text("Sorry")).send("x")
    assert turn.steps[0]["error"] and turn.memory == []


def test_ordinary_numbers_can_be_saved():
    fact = "Window is 120 x 140 cm, door is 200 x 90 cm"
    assert assistant(call("remember", text=fact, replaces=None), text("Ok")).send("x").memory[0]["text"] == fact


def checked(*reports):
    client = FakeClient(
        call("search_products", **SEARCH), text("A solid red shoe [[B000000001]]."), text("A red shoe [[B000000001]]."),
        reports=reports,
    )  # fmt: skip
    return Assistant(Toolbox(FakeSearch()), client, fact_check=True)


def test_unsupported_detail_is_corrected_once():
    a = checked([claim("solid red")], [claim("red")])
    turn = a.send("red shoes")
    assert turn.reply == "A red shoe [[B000000001]]." and turn.unsupported == ["solid red"]
    assert "solid red" in a.client.requests[2]["input"][-1]["content"]


@pytest.mark.parametrize(
    "report",
    [
        [],
        [claim("solid red", "implied")],
        [claim("solid red", misleading=False)],
        openai.APIConnectionError(request=httpx2.Request("POST", "http://test")),  # the check itself is down
    ],
)
def test_reply_goes_out_as_it_is(report):
    turn = checked(report).send("red shoes")
    assert turn.reply == "A solid red shoe [[B000000001]]." and turn.unsupported == []
