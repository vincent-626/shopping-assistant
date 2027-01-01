"""Do the assistant's long search queries find fewer of the right products than shorter ones?

Takes the searches of recorded conversations about ESCI queries, cuts them after a few words, and counts products with
the label Exact among the results. Uses no language model.

    python benchmarks/query_length.py data/conversation_eval/*/results.jsonl
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

from shopping_assistant.evaluation.metrics import EXACT, ci95
from shopping_assistant.evaluation.run import load
from shopping_assistant.paths import RESULTS
from shopping_assistant.search.service import Search

LENGTHS = (3, 4, 5, 6, 8)
SHOWN = 8  # results the assistant sees


def main(paths: list[str]):
    queries, qrels = {}, {}
    for split in ("tune", "dev"):
        q, r = load(split)
        queries |= q
        qrels |= r
    searches: dict[str, set] = {}  # query id -> (query, brand, color) of every first search about it
    for path in paths:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                steps = [s["input"] for t in row["turns"] for s in t["steps"] if s["tool"] == "search_products"]
                if row["case"].startswith("esci-") and steps and row.get("group") != "changes mind":
                    first = steps[0]
                    key = (first["query"], first.get("brand"), first.get("color"))
                    searches.setdefault(row["case"].removeprefix("esci-"), set()).add(key)
    search = Search("reranked")

    @cache
    def found(query: str, brand: str | None, color: str | None, qid: str) -> int:
        products = search.search(query, brand, color, limit=SHOWN)
        return sum(qrels[qid].get(p["product_id"]) == EXACT for p in products)

    def one(qid: str) -> dict[str, list[float]]:
        """Mean over the searches of a query, so that every query counts once: [any exact product, how many]."""
        cut = {f"first {n} words": [(" ".join(q.split()[:n]), b, c) for q, b, c in searches[qid]] for n in LENGTHS}
        variants = {"as written": list(searches[qid]), **cut, "typed by a person": [(queries[qid], None, None)]}
        counts = {name: [found(*s, qid) for s in tried] for name, tried in variants.items()}
        return {name: [np.mean([n > 0 for n in c]), np.mean(c)] for name, c in counts.items()}

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(one, sorted(searches)))
    words = [len(q.split()) for s in searches.values() for q, _, _ in s]
    report = {
        "queries": len(rows),
        "searches": len(words),
        "mean_words": round(float(np.mean(words)), 1),
        "results": {},
    }
    base = np.array([r["as written"] for r in rows])
    for name in rows[0]:
        v = np.array([r[name] for r in rows])
        report["results"][name] = {}
        for i, metric in enumerate(("any exact in top 8", "exact in top 8")):
            low, high = ci95(v[:, i] - base[:, i])
            report["results"][name][metric] = {
                "mean": round(float(v[:, i].mean()), 3),
                "minus_as_written": round(float((v - base)[:, i].mean()), 3),
                "ci95": [round(float(low), 3), round(float(high), 3)],
            }
        print(f"{name:18}", report["results"][name])
    print({k: v for k, v in report.items() if k != "results"})
    (RESULTS / "query_length.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
