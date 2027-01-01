import httpx2
import openai
import pytest
from fakes import FakeClient, FakeSearch, call, text
from fastapi.testclient import TestClient

from shopping_assistant.online import app as online
from shopping_assistant.online.experiment import Experiment, Variant, compare, uneven_split_p, visitors_needed
from shopping_assistant.online.store import Store

VISITOR = "visitor-0001"
SEARCH = {"query": "red shoes", "brand": None, "color": None}


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(online, "Search", lambda system: FakeSearch())

    def make(*responses):
        store = Store(tmp_path / "log.db")
        return TestClient(online.create_app(store, lambda: FakeClient(*responses))), store

    return make


def say(client, message, **extra):
    return client.post("/api/chat", json={"visitor": VISITOR, "text": message, **extra})


def test_chat_logs_turns_and_feedback(chat):
    client, store = chat(call("search_products", **SEARCH), text("Try [[B000000001]]."), text("You're welcome."))
    first = say(client, "red shoes").json()
    assert first["products"][0]["title"] == "Red Shoe"
    assert say(client, "thanks", conversation=first["conversation"]).json()["turn"] == 1
    event = {"visitor": VISITOR, "conversation": first["conversation"], "turn": 0, "kind": "down", "comment": "too red"}
    assert client.post("/api/event", json=event).status_code == 204
    [bad] = store.suspicious()
    assert bad["reasons"] == ["rated down"] and bad["comment"] == "too red" and bad["messages"] == ["red shoes"]
    [(_, [row])] = store.outcomes(online.EXPERIMENT.name).items()
    assert row["thumbs_down"] == 1 and row["clicked"] == 0


def test_failed_tool_calls_are_listed_for_review(chat):
    client, store = chat(call("search_products", wrong="x"), text("Sorry"))
    say(client, "red shoes")
    assert [bad["reasons"] for bad in store.suspicious()] == [["tool error"]]


def test_other_visitors_cannot_use_a_conversation(chat):
    client, _ = chat(text("Hi"))
    cid = say(client, "hi").json()["conversation"]
    stranger = {"visitor": "someone-else", "conversation": cid}
    assert client.post("/api/chat", json={**stranger, "text": "hi"}).status_code == 404
    assert client.post("/api/event", json={**stranger, "turn": 0, "kind": "up"}).status_code == 404


def test_model_outage_is_a_503_and_the_chat_continues(chat):
    down = openai.APIConnectionError(request=httpx2.Request("POST", "http://test"))
    client, _ = chat(text("Hi"), down, text("Back again"))
    cid = say(client, "hi").json()["conversation"]
    assert say(client, "hello?", conversation=cid).status_code == 503
    assert say(client, "hello?", conversation=cid).json()["reply"] == "Back again"


def test_cart_is_shared_by_page_and_chat_and_only_the_page_orders(chat):
    client, store = chat(
        call("search_products", **SEARCH),
        call("set_cart_quantity", product_id="B000000001", quantity=1),
        text("It is in your cart."),
        text("You have three."),
        text("Thanks for the order."),
    )
    me = {"visitor": VISITOR}
    first = say(client, "add a red shoe").json()
    me["conversation"] = first["conversation"]
    assert first["cart"][0]["quantity"] == 1 and not first["checkout"]

    change = {**me, "product_id": "B000000001", "quantity": 3}
    assert client.post("/api/cart/set", json=change).json()[0]["quantity"] == 3
    assert client.post("/api/cart/set", json={**change, "quantity": 11}).status_code == 422
    assert client.post("/api/cart/set", json={**change, "product_id": "B999999999"}).status_code == 404
    assert say(client, "what is in it?", conversation=me["conversation"]).json()["cart"][0]["quantity"] == 3

    assert client.post("/api/order", json={**me, "expected": {"B000000001": 1}}).status_code == 409  # outdated page
    number = client.post("/api/order", json={**me, "expected": {"B000000001": 3}}).json()["order"]
    assert len(number) == 8 and client.post("/api/cart", json=me).json() == []
    assert client.post("/api/order", json={**me, "expected": {}}).status_code == 409  # nothing to order
    say(client, "done", conversation=me["conversation"])
    assert client.post("/api/cart", json={"visitor": "someone-else"}).json() == []


def test_model_hears_about_cart_changes_on_the_page(chat, tmp_path):
    fake = FakeClient(call("search_products", **SEARCH), text("Try [[B000000001]]."), text("Ok"), text("Bye"))
    client = TestClient(online.create_app(Store(tmp_path / "log.db"), lambda: fake))
    cid = say(client, "red shoes").json()["conversation"]
    me = {"visitor": VISITOR, "conversation": cid}
    client.post("/api/cart/set", json={**me, "product_id": "B000000001", "quantity": 2})
    say(client, "nice", conversation=cid)
    assert online.CART_CHANGED in [m.get("content") for m in fake.requests[-1]["input"]]
    client.post("/api/order", json={**me, "expected": {"B000000001": 2}})
    say(client, "bye", conversation=cid)
    notes = [m["content"] for m in fake.requests[-1]["input"] if m.get("role") == "developer"]
    assert notes == [online.CART_CHANGED, online.ORDERED]


def test_memory_lasts_between_chats_and_can_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(online, "Search", lambda system: FakeSearch())
    fake = FakeClient(call("remember", text="Wears size 11", replaces=None), text("Noted."), text("Hi"), text("Bye"))
    client = TestClient(online.create_app(Store(tmp_path / "log.db"), lambda: fake))
    me = {"visitor": VISITOR}
    assert say(client, "I wear size 11").json()["memory"] == [{"id": 1, "text": "Wears size 11"}]
    cid = say(client, "hello again").json()["conversation"]  # a new chat
    note = fake.requests[-1]["input"][0]
    assert note["role"] == "user" and "Wears size 11" in note["content"]
    assert client.post("/api/memory", json={"visitor": "someone-else"}).json() == []
    assert client.post("/api/memory/forget", json={**me, "fact_id": 1}).json() == []
    assert client.post("/api/memory/forget", json={**me, "fact_id": 1}).status_code == 404
    assert say(client, "bye", conversation=cid).json()["memory"] == []
    assert "about me: []" in fake.requests[-1]["input"][-2]["content"]


def test_card_numbers_are_not_logged(chat):
    client, store = chat(text("I did not save 4111 1111 1111 1111."))
    say(client, "my card is 4111-1111-1111-1111, size 11")
    with store._db() as db:
        [trace] = [r["trace"] for r in db.execute("select trace from turns")]
    assert "4111" not in trace and "size 11" in trace


def test_page_is_served(chat):
    assert "Shopping assistant" in chat()[0].get("/").text


def test_assignment_is_stable_and_even():
    e = Experiment("x", (Variant("control"), Variant("treatment")))
    names = [e.assign(f"visitor-{i}").name for i in range(10_000)]
    assert names == [e.assign(f"visitor-{i}").name for i in range(10_000)]
    assert 4800 < names.count("control") < 5200


def test_statistics():
    assert uneven_split_p([500, 500]) == 1 and uneven_split_p([600, 400]) < 0.001
    low, high = compare([0, 1] * 500, [1, 1, 0] * 333)["ci95"]
    assert low > 0 and low < 1 / 6 < high
    assert 3700 < visitors_needed(0.10, 0.02) < 3900  # textbook value: 3,841
