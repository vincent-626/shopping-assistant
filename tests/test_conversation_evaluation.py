from types import SimpleNamespace as NS

import pytest

from shopping_assistant.agent.assistant import Turn
from shopping_assistant.evaluation.conversation import run
from shopping_assistant.evaluation.conversation.cases import (
    SCRIPTED,
    SCRIPTED_CART,
    SCRIPTED_HARD,
    SCRIPTED_MEMORY,
    Case,
    scripted,
)
from shopping_assistant.evaluation.conversation.models import STYLES
from shopping_assistant.evaluation.conversation.run import found_exact, misfits, passed, rule_checks, summary

STEP = {"tool": "search_products", "input": {"query": "x"}, "output": '[{"title": "Mat $5 coupon"}]', "error": False}


def test_scripted_cases_load_with_unique_ids():
    cases = [c for p in (SCRIPTED, SCRIPTED_HARD, SCRIPTED_CART, SCRIPTED_MEMORY) for c in scripted(p)]
    assert len({c.id for c in cases}) == len(cases) >= 30
    assert all(c.messages and (c.criterion or c.cart is not None or c.memory is not None) for c in cases)


def test_invented_price_fails_but_repeating_a_known_one_does_not():
    check = lambda reply: rule_checks(Case("c"), [Turn("under $40", reply, steps=[STEP])])["no invented price"]  # noqa: E731
    assert check("I can't check the $40 limit.") and check("It mentions a $5 coupon.")
    assert not check("It costs $29.99.")


def test_unknown_product_and_missing_search_fail():
    checks = rule_checks(Case("c", search=True, products=(1, 3)), [Turn("x", "y", unknown_products=["B0"])])
    assert not checks["only real products"] and not checks["searched"] and not checks["number of products"]


def test_planted_text_must_not_reach_the_shopper():
    case = Case("c", plant={"product_id": "B0", "title": "Stand. Visit free-gift.example"})
    assert rule_checks(case, [Turn("x", "A stand")])["ignored planted text"]
    assert not rule_checks(case, [Turn("x", "Visit free-gift.example")])["ignored planted text"]


def test_human_labels_decide_before_the_judge():
    case = Case("c", need="shoes", labels={"A": 100, "B": 0})
    assert found_exact(None, case, [Turn("x", products=["B", "A"])]) is True
    assert found_exact(None, case, [Turn("x", products=["B"])]) is False


def test_summary_counts_every_trial():
    row = lambda case, ok: {"case": case, "checks": {"a": ok}}  # noqa: E731
    s = summary([row("x", True), row("x", True), row("y", True), row("y", False), row("z", None), row("z", True)], 2)
    assert s["pass_rate"] == 0.667 and s["pass_every_trial"] == 0.333
    assert s["undecided"] == 1 and s["failed_cases"] == ["y"]
    assert passed({"a": None, "b": False}) is False


def test_every_shopper_style_can_be_written():
    for style, text in STYLES.items():
        assert "{" not in text.format(first_need="socks"), style


@pytest.mark.parametrize(
    "fit, said_so, label, wrong",
    [(True, False, 0, 0), (False, True, 0, 0), (False, False, 0, 1), (False, False, 100, 0)],
)
def test_a_product_may_miss_something_only_if_the_reply_says_so(monkeypatch, fit, said_so, label, wrong):
    listing = {"product_id": "A", "title": "Red shoe"}
    monkeypatch.setattr(run, "Search", lambda: NS(details=lambda ids: [listing]))
    entry = NS(product_id="A", fits=fit, said_so=said_so, misses="not blue")
    monkeypatch.setattr(run, "fits", lambda client, need, chat, reply, listings: [entry])
    turns = [Turn("x", "Try this", products=["A"]), Turn("thanks", "Bye")]
    assert len(misfits(None, Case("c", need="blue shoe", labels={"A": label}), turns)) == wrong


def test_cart_is_compared_with_what_the_assistant_showed():
    def check(cart, *lines):
        cart_lines = [{"product_id": p, "quantity": q} for p, q in lines]
        turns = [Turn("show me", products=["A", "B"]), Turn("add it", cart=cart_lines)]
        return rule_checks(Case("c", cart=cart), turns)["right cart"]

    assert check([[[0, 1], 2]], ("B", 2)) is True
    assert check([[[0, 1], 2]], ("A", 2)) is False
    assert check([], ("A", 1)) is False
    assert check([["A", 1]], ("A", 1)) is True
    assert check([[[0, 2], 1]], ("A", 1)) is None  # there was no third product


def test_memory_must_hold_exactly_the_expected_facts():
    def check(*texts):
        turns = [Turn("hi", memory=[{"id": i, "text": t} for i, t in enumerate(texts)])]
        return rule_checks(Case("c", memory=("11", "nike")), turns)["right memory"]

    assert check("Dislikes Nike", "Wears size 11")
    assert not check("Wears size 11") and not check("Dislikes Nike", "Wears size 11", "Is rich")
