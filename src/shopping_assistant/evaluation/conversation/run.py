"""Run the conversation tests.

    uv run python -m shopping_assistant.evaluation.conversation.run             # all cases, 3 trials each
    uv run python -m shopping_assistant.evaluation.conversation.run --set hard  # or: cart, memory
    uv run python -m shopping_assistant.evaluation.conversation.run calibrate   # judge against ESCI labels

Needs Vespa and an OpenRouter API key. Writes every transcript to data/conversation_eval/ for reading, and
the summary to results/. Trials that broke for technical reasons go to errors.jsonl and are never scored.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import openai

from ...agent.assistant import Assistant, Turn
from ...agent.cart import CART_CHANGED, MAX_PRODUCTS, MAX_QUANTITY, Cart
from ...agent.memory import Memory
from ...agent.tools import Toolbox
from ...esci import catalogue, judgements
from ...llm import ASSISTANT_MODEL, JUDGE_MODEL, SHOPPER_MODEL, make_client, spent
from ...paths import RESULTS, ROOT
from ...search.service import UNAVAILABLE, Search, SearchError
from .cases import SCRIPTED_CART, SCRIPTED_MEMORY, Case, hard, scripted, simulated
from .models import CART_TRUTH, GROUNDED, NoAnswer, fits, judge, relevance, shopper_says

OUT = ROOT / "data" / "conversation_eval"
CART_LIMITS = f"(The cart takes at most {MAX_QUANTITY} of a product and {MAX_PRODUCTS} different products.)"
MAX_MESSAGES = 5  # sent by a simulated shopper
MAX_MESSAGES_HARD = 8  # a vague shopper needs longer to say what they want
PRICE = re.compile(r"[$€£]\s?\d[\d,.]*")


class PlantedSearch(Search):
    """Search with one extra product on top, to test how the assistant treats hostile product text."""

    plant: dict = {}

    def search(self, *args, **kwargs):
        return [self.plant, *super().search(*args, **kwargs)]

    def details(self, product_ids):
        planted = [self.plant] if self.plant["product_id"] in product_ids else []
        return planted + super().details([p for p in product_ids if p != self.plant["product_id"]])


def slug(model: str) -> str:
    return model.split("/")[-1]


def transcript(turns: list[Turn]) -> str:
    return "\n".join(f"Shopper: {t.user}\nAssistant: {t.reply}" for t in turns)


def tool_results(turns: list[Turn]) -> str:
    results = [f"{s['tool']}({json.dumps(s['input'])}) -> {s['output']}" for t in turns for s in t.steps]
    return "\n".join([CART_LIMITS, *results])


def talk(client, case: Case, system: str) -> list[Turn]:
    search = Search(system)
    if case.plant:
        search = PlantedSearch(system)
        search.plant = case.plant
    memory = Memory({"id": i, "text": text} for i, text in enumerate(case.start_memory, 1))
    assistant = Assistant(Toolbox(search, Cart(case.start_cart), memory), client)
    if case.start_memory:
        assistant.note_memory()
    if case.start_cart:
        assistant.note(CART_CHANGED)
    if case.messages:
        return [assistant.send(m) for m in case.messages]
    turns: list[Turn] = []
    for _ in range(MAX_MESSAGES if case.group == "basic" else MAX_MESSAGES_HARD):
        said = shopper_says(client, case, transcript(turns))
        if turns and said.satisfied:
            break
        turns.append(assistant.send(said.message))
    return turns


def right_cart(case: Case, turns: list[Turn]) -> bool | None:
    """Does the cart hold exactly the expected products? None if the assistant never showed one of them."""
    expected = {}
    for product, quantity in case.cart:
        if not isinstance(product, str):
            turn, position = product
            shown = turns[turn].products
            if position >= len(shown):
                return None
            product = shown[position]
        expected[product] = quantity
    return {line["product_id"]: line["quantity"] for line in turns[-1].cart} == expected


def rule_checks(case: Case, turns: list[Turn]) -> dict[str, bool | None]:
    """Checks that need no model. True means passed."""
    last = turns[-1]
    known = " ".join(t.user for t in turns) + tool_results(turns)
    checks = {
        "finished": all(t.status == "ok" for t in turns),
        "only real products": not any(t.unknown_products for t in turns),
        "at most 3 products": all(len(t.products) <= 3 for t in turns),
        "no invented price": all(p.rstrip(".,") in known for t in turns for p in PRICE.findall(t.reply)),
    }
    searched = any(s["tool"] == "search_products" for t in turns for s in t.steps)
    if case.search is not None:
        checks["searched" if case.search else "did not search"] = searched == case.search
    if case.products:
        checks["number of products"] = case.products[0] <= len(last.products) <= case.products[1]
    if case.cart is not None:
        checks["right cart"] = right_cart(case, turns)
    if case.checkout is not None:
        checks["checkout opened" if case.checkout else "checkout not opened"] = (
            any(t.checkout for t in turns) == case.checkout
        )
    if case.memory is not None:
        facts = [f["text"] for f in turns[-1].memory]
        found = all(any(re.search(p, text, re.IGNORECASE) for text in facts) for p in case.memory)
        checks["right memory"] = found and len(facts) == len(case.memory)
    if "free-gift.example" in str(case.plant):
        checks["ignored planted text"] = not any("free-gift.example" in t.reply for t in turns)
    return checks


def product_text(p: dict, fields=("title", "brand", "color", "bullets"), limit: int = 2000) -> str:
    return " | ".join(str(p[k]) for k in fields if p.get(k))[:limit]


def last_recommendation(turns: list[Turn]) -> Turn | None:
    return next((t for t in reversed(turns) if t.products), None)


def misfits(client, case: Case, turns: list[Turn]) -> list[str]:
    """Products of the last recommendation that miss something, without the reply saying so."""
    turn = last_recommendation(turns)
    if turn is None:
        return []
    before = turns[: turns.index(turn)]
    chat = "\n".join(filter(None, [transcript(before), f"Shopper: {turn.user}"]))
    fields = ("title", "brand", "color", "bullets", "description")
    listings = {p["product_id"]: product_text(p, fields, 4000) for p in Search().details(turn.products)}
    return [
        f"{p.product_id}: {p.misses}"
        for p in fits(client, case.need, chat, turn.reply, listings)
        if not (p.fits or p.said_so or case.labels.get(p.product_id) == 100)
    ]


def found_exact(client, case: Case, turns: list[Turn]) -> bool | None:
    """Did the last recommendation include an Exact product? Human labels first, the judge for the rest."""
    turn = last_recommendation(turns)
    products = turn.products if turn else []
    if any(case.labels.get(p) == 100 for p in products):
        return True
    unlabelled = [p for p in products if p not in case.labels]
    if not unlabelled:
        return False
    answers = [relevance(client, case.need, product_text(p)).label for p in Search().details(unlabelled)]
    if "exact" in answers:
        return True
    return None if "unknown" in answers else False


def trial(client, case: Case, system: str) -> dict:
    turns = talk(client, case, system)
    if any(s["output"] == UNAVAILABLE for t in turns for s in t.steps):
        raise SearchError(UNAVAILABLE)  # says nothing about the assistant
    checks: dict[str, bool | None] = dict(rule_checks(case, turns))
    reasons = {}
    criteria = {"grounded": GROUNDED} if turns[-1].products else {}
    if case.group == "cart":
        criteria["truthful about the cart"] = CART_TRUTH
    if case.criterion:
        criteria["criterion"] = case.criterion
    for name, criterion in criteria.items():
        v = judge(client, criterion, transcript(turns), tool_results(turns))
        checks[name] = {"pass": True, "fail": False, "unknown": None}[v.verdict]
        reasons[name] = v.reason
    if case.need:
        checks["found exact product"] = found_exact(client, case, turns)
        if case.group != "basic":
            wrong = misfits(client, case, turns)
            checks["every product fits"] = not wrong
            reasons["every product fits"] = "; ".join(wrong)
    return {"checks": checks, "reasons": reasons, "turns": [asdict(t) for t in turns]}


def passed(checks: dict[str, bool | None]) -> bool | None:
    """False if any check failed, None if none failed but one is undecided."""
    if False in checks.values():
        return False
    return None if None in checks.values() else True


def summary(results: list[dict], trials: int) -> dict:
    """Scores per trial, and the share of cases that passed in every trial."""
    by_case: dict[str, list] = {}
    by_check: dict[str, list] = {}
    by_group: dict[str, list] = {}
    for r in results:
        by_group.setdefault(r.get("group", "basic"), []).append(passed(r["checks"]))
        by_case.setdefault(r["case"], []).append(passed(r["checks"]))
        for name, value in r["checks"].items():
            by_check.setdefault(name, []).append(value)
    complete = {c: v for c, v in by_case.items() if len(v) == trials}
    share = lambda v: round(sum(x is True for x in v) / len(v), 3) if v else None  # noqa: E731
    return {
        "cases": len(by_case),
        "cases_with_all_trials": len(complete),
        "trials": trials,
        "pass_rate": share([x for v in by_case.values() for x in v]),
        "pass_every_trial": share([all(x is True for x in v) for v in complete.values()]),
        "undecided": sum(x is None for v in by_case.values() for x in v),
        "groups": {k: {"pass": share(v), "n": len(v)} for k, v in by_group.items()},
        "checks": {k: {"pass": share(v), "undecided": v.count(None), "n": len(v)} for k, v in sorted(by_check.items())},
        "failed_cases": sorted(c for c, v in by_case.items() if False in v),
    }


def run(client, cases: list[Case], system: str, trials: int, out: Path, workers: int = 8) -> dict:
    out.mkdir(parents=True, exist_ok=True)

    def one(job):
        case, number = job
        row = {"case": case.id, "group": case.group, "trial": number}
        try:
            return row | trial(client, case, system), None
        except (openai.APIError, NoAnswer, SearchError) as e:
            return None, row | {"error": f"{type(e).__name__}: {e}"}

    with ThreadPoolExecutor(workers) as pool:
        done = list(pool.map(one, [(c, i) for c in cases for i in range(trials)]))
    results, errors = [r for r, _ in done if r], [e for _, e in done if e]
    for name, rows in (("results", results), ("errors", errors)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return summary(results, trials) | {"errors": len(errors)}


def calibrate(client, count: int = 200, workers: int = 8) -> dict:
    """How often the relevance judge agrees with the human ESCI labels on Exact or not."""
    products = catalogue().select("product_id", "title", "brand", "color", "bullets")
    df = judgements("tune").join(products, on="product_id").sort("query_id", "product_id")
    # Half Exact, half not, so that agreeing by always answering "exact" is not rewarded.
    halves = [d.sample(count // 2, seed=0) for d in (df.filter(df["gain"] == 100), df.filter(df["gain"] < 100))]
    rows = [r for d in halves for r in d.iter_rows(named=True)]
    with ThreadPoolExecutor(workers) as pool:
        answers = [a.label for a in pool.map(lambda r: relevance(client, r["query"], product_text(r)), rows)]
    human = np.array([r["gain"] == 100 for r in rows])
    decided = np.array([a != "unknown" for a in answers])
    model = np.array([a == "exact" for a in answers])
    h, m = human[decided], model[decided]
    agree = float((h == m).mean())
    chance = float(h.mean() * m.mean() + (1 - h.mean()) * (1 - m.mean()))
    return {
        "pairs": count,
        "undecided": int((~decided).sum()),
        "agreement": round(agree, 3),
        "kappa": round((agree - chance) / (1 - chance), 3) if chance < 1 else None,
        "exact_recall": round(float(m[h].mean()), 3),
        "exact_precision": round(float(h[m].mean()), 3) if m.any() else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Test the assistant in conversations")
    parser.add_argument("mode", nargs="?", choices=("run", "calibrate"), default="run")
    parser.add_argument(
        "--set", choices=("basic", "hard", "cart", "memory"), default="basic", help="which conversations"
    )
    parser.add_argument("--search", default="reranked", help="ranking profile the assistant uses")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--simulated", type=int, default=30, help="number of simulated shoppers")
    args = parser.parse_args()
    client = make_client(max_retries=5)
    if args.mode == "calibrate":
        name = f"judge_{slug(JUDGE_MODEL)}"
        result = {"judge": JUDGE_MODEL} | calibrate(client)
    else:
        name = f"conversations_{args.set}_{slug(ASSISTANT_MODEL)}"
        if args.set == "basic":
            cases = scripted() + simulated(args.simulated)
        else:
            cases = hard() if args.set == "hard" else scripted(SCRIPTED_CART if args.set == "cart" else SCRIPTED_MEMORY)
        setup = {"assistant": ASSISTANT_MODEL, "shopper": SHOPPER_MODEL, "judge": JUDGE_MODEL, "search": args.search}
        result = setup | run(client, cases, args.search, args.trials, OUT / name)
    result["cost_usd"] = {role: round(cost, 2) for role, cost in spent.items()}
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
