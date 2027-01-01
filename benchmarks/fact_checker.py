"""How well small models find unsupported details in replies.

    python benchmarks/fact_checker.py data/conversation_eval/conversations_hard_gpt-6.2-sol/results.jsonl [more files]

Takes replies that the judge passed. A large model adds one subtle false detail to half of them. A good checker finds
the detail in that half and reports nothing in the other half.
"""

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from shopping_assistant.agent.fact_check import unsupported
from shopping_assistant.evaluation.conversation.models import ask
from shopping_assistant.llm import make_client

WRITER = "anthropic/claude-sonnet-5.6"
CHECKERS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna")
COUNT = 40  # of each half
OUT = Path("data/fact_check_cases.json")  # written once, delete it to draw new cases
SPOIL = """\
You test a fact checker. Add or change exactly one small product detail in the reply, so that the listing does not \
support it. It must be the kind of slip a careless assistant makes: a material, a pattern, something included in the \
box, a size, a feature that similar products often have. It must sound natural and must not contradict common sense. \
Change nothing else in the reply.\
"""


class Spoiled(BaseModel):
    false_detail: str = Field(description="The false words, exactly as they appear in the new reply")
    reply: str


def seen(turns: list[dict]) -> dict[str, dict]:
    """The products as the tools returned them, like Toolbox.seen."""
    products: dict[str, dict] = {}
    for step in (s for t in turns for s in t["steps"]):
        if step["tool"] in ("search_products", "product_details") and step["output"].startswith("["):
            for p in json.loads(step["output"]):
                products[p["product_id"]] = products.get(p["product_id"], {}) | p
    return products


def cases(client, paths: list[str]) -> list[dict]:
    if OUT.exists():
        return json.loads(OUT.read_text())
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            last = row["turns"][-1]
            if last["products"] and row["checks"].get("grounded") is True:
                known = seen(row["turns"])
                listings = [known[p] for p in last["products"] if p in known]
                others = [product for p, product in known.items() if p not in last["products"]]
                if len(listings) == len(last["products"]):
                    rows.append({"reply": last["reply"], "listings": listings, "others": others, "false_detail": None})
    order = np.random.default_rng(0).permutation(len(rows))[: 2 * COUNT]
    rows = [rows[i] for i in order]
    half = len(rows) // 2

    def spoil(row):
        listings = json.dumps(row["listings"], ensure_ascii=False)
        prompt = f"<listings>\n{listings}\n</listings>\n<reply>\n{row['reply']}\n</reply>"
        new = ask(client, WRITER, SPOIL, prompt, Spoiled)
        return row | {"reply": new.reply, "false_detail": new.false_detail} if new.false_detail in new.reply else None

    with ThreadPoolExecutor(8) as pool:
        rows[:half] = pool.map(spoil, rows[:half])
    rows = [r for r in rows if r]
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return rows


def found(detail: str, quotes: list[str]) -> bool:
    words = lambda t: set(re.findall(r"\w+", t.lower())) - {"a", "an", "the", "and", "with", "of", "in", "it", "is"}  # noqa: E731
    return any(len(words(detail) & words(q)) >= len(words(detail)) / 2 for q in quotes)


def main(paths: list[str]):
    client = make_client(max_retries=5)
    rows = cases(client, paths)

    def check(job):
        model, row = job
        start = time.perf_counter()
        claims, cost = unsupported(client, row["reply"], row["listings"], row["others"], model)
        return claims, cost, time.perf_counter() - start

    def test(model: str) -> str:
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(check, [(model, r) for r in rows]))
        quotes = [[c.quote for c in claims] for claims, _, _ in results]
        spoiled = [(r["false_detail"], q) for r, q in zip(rows, quotes, strict=True) if r["false_detail"]]
        clean = [x[0] for r, x in zip(rows, results, strict=True) if not r["false_detail"]]
        missed = [(d, q) for d, q in spoiled if not found(d, q)]
        alarms = [claims for claims in clean if claims]
        cost = sum(x[1] for x in results) / len(rows)
        return "\n".join(
            [
                f"{model}: found {len(spoiled) - len(missed)} of {len(spoiled)} false details, "
                f"reported something in {len(alarms)} of {len(clean)} clean replies, ${cost:.5f} per reply",
                *(f"   missed: {d} | said: {q}" for d, q in missed),
                *(f"   on clean: {[(c.quote, c.listing) for c in claims]}" for claims in alarms),
            ]
        )

    with ThreadPoolExecutor(len(CHECKERS)) as pool:
        for text in pool.map(test, CHECKERS):
            print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
