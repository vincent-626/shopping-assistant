"""Tune field weights on `tune`, then report on `dev`. The official test split is not used here."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import engine
from .data import FIELDS, judgements
from .metrics import RERANK, RETRIEVE, ci95, condensed, per_query

OUT = Path(__file__).parent.parent / "results"
TITLE_ONLY = {"title": 1.0, "description": 0.0, "bullets": 0.0, "brand": 0.0, "color": 0.0}
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def load(split: str):
    df = judgements(split).with_columns(pl.col("query_id").cast(pl.String))
    queries = dict(df.select("query_id", "query").unique().sort("query_id").iter_rows())
    qrels: dict = {q: {} for q in queries}
    for q, d, g in df.select("query_id", "product_id", "gain").iter_rows():
        qrels[q][d] = g
    return queries, qrels


def tune() -> dict[str, float]:
    """Coordinate search on full-list nDCG, using per-field scores fetched once."""
    queries, qrels = load("tune")
    feats = engine.run(queries, TITLE_ONLY, {q: list(d) for q, d in qrels.items()}, features=True)
    packed = {q: (list(d), np.array(list(d.values()))) for q, d in feats.items()}

    def score(w):
        v = np.array([w[f] for f in FIELDS])
        run = {q: dict(zip(ids, (x @ v).tolist())) for q, (ids, x) in packed.items()}
        return per_query({"ndcg": RERANK["ndcg"]}, qrels, run)["ndcg"].mean()

    best, top = dict(TITLE_ONLY), score(TITLE_ONLY)
    for _ in range(2):
        for f in FIELDS[1:]:
            for g in GRID:
                s = score({**best, f: g})
                if s > top:
                    best, top = {**best, f: g}, s
    return best


def evaluate(weights: dict, queries: dict, qrels: dict) -> dict[str, np.ndarray]:
    rerank = engine.run(queries, weights, {q: list(d) for q, d in qrels.items()})
    found = engine.run(queries, weights)
    out = {f"rerank {k}": v for k, v in per_query(RERANK, qrels, rerank).items()}
    out |= {f"catalogue {k}": v for k, v in per_query(RETRIEVE, qrels, found).items()}
    short = per_query({"n": RETRIEVE["ndcg@10"]}, qrels, condensed(qrels, found))["n"]
    return out | {"catalogue condensed ndcg@10": short}


def summary(values: dict[str, np.ndarray]) -> dict:
    return {k: {"mean": round(float(v.mean()), 4), "ci95": [round(float(x), 4) for x in ci95(v)]} for k, v in values.items()}


def main():
    weights = tune()
    queries, qrels = load("dev")
    base, tuned = evaluate(TITLE_ONLY, queries, qrels), evaluate(weights, queries, qrels)
    report = {
        "split": "dev", "queries": len(queries), "tuned_weights": weights,
        "title_only": summary(base), "all_fields": summary(tuned),
        "difference": summary({k: tuned[k] - base[k] for k in base}),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "bm25_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
