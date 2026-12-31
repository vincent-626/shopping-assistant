from shopping_assistant.agent.assistant import Turn
from shopping_assistant.evaluation.conversation.cases import Case, scripted
from shopping_assistant.evaluation.conversation.run import found_exact, passed, rule_checks, summary

STEP = {"tool": "search_products", "input": {"query": "x"}, "output": '[{"title": "Mat $5 coupon"}]', "error": False}


def test_scripted_cases_load_with_unique_ids():
    cases = scripted()
    assert len({c.id for c in cases}) == len(cases) >= 12
    assert all(c.messages and c.criterion for c in cases)


def test_invented_price_fails_but_repeating_a_known_one_does_not():
    check = lambda reply: rule_checks(Case("c"), [Turn("under $40", reply, steps=[STEP])])["no invented price"]  # noqa: E731
    assert check("I can't check the $40 limit.") and check("It mentions a $5 coupon.")
    assert not check("It costs $29.99.")


def test_unknown_product_and_missing_search_fail():
    checks = rule_checks(Case("c", search=True, products=(1, 3)), [Turn("x", "y", unknown_products=["B0"])])
    assert not checks["only real products"] and not checks["searched"] and not checks["number of products"]


def test_planted_text_must_not_reach_the_shopper():
    case = Case("c", plant={"product_id": "B0"})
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
