"""Tune the hybrid weight on `tune`, then compare systems on `dev`. The official test split is not used here."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import engine
from .data import judgements
from .metrics import RERANK, RETRIEVE, ci95, condensed, per_query

OUT = Path(__file__).parent.parent / "results"
GRID = [0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1]


def load(split: str):
    df = judgements(split).with_columns(pl.col("query_id").cast(pl.String))
    queries = dict(df.select("query_id", "query").unique().sort("query_id").iter_rows())
    qrels: dict = {q: {} for q in queries}
    for q, d, g in df.select("query_id", "product_id", "gain").iter_rows():
        qrels[q][d] = g
    return queries, qrels


def tune() -> tuple[float, dict[float, float]]:
    """Keyword weight with the best ranking of labelled products. Scores are fetched once."""
    queries, qrels = load("tune")
    feats = engine.run(queries, "hybrid", {q: list(d) for q, d in qrels.items()}, features=True)
    curve = {}
    for w in GRID:
        run = {q: {d: w * f["bm25(title)"] + f["cosine"] for d, f in docs.items()} for q, docs in feats.items()}
        curve[w] = round(float(per_query(RERANK, qrels, run)["ndcg"].mean()), 4)
    return max(curve, key=curve.get), curve


def evaluate(system: str, queries: dict, qrels: dict, **extra) -> dict[str, np.ndarray]:
    rerank = engine.run(queries, system, {q: list(d) for q, d in qrels.items()}, **extra)
    found = engine.run(queries, system, **extra)
    out = {f"rerank {k}": v for k, v in per_query(RERANK, qrels, rerank).items()}
    out |= {f"catalogue {k}": v for k, v in per_query(RETRIEVE, qrels, found).items()}
    short = per_query({"n": RETRIEVE["ndcg@10"]}, qrels, condensed(qrels, found))["n"]
    return out | {"catalogue condensed ndcg@10": short}


def summary(values: dict[str, np.ndarray]) -> dict:
    return {k: {"mean": round(float(v.mean()), 4), "ci95": [round(float(x), 4) for x in ci95(v)]} for k, v in values.items()}


def main():
    weight, curve = tune()
    queries, qrels = load("dev")
    sample = dict(list(queries.items())[:320])
    report = {"split": "dev", "queries": len(queries), "hybrid_w_bm25": weight, "tuning_curve": curve, "systems": {}}
    base = None
    for system in engine.SYSTEMS:
        extra = {"input.query(w_bm25)": weight} if system == "hybrid" else {}
        scores = evaluate(system, queries, qrels, **extra)
        base = base or scores
        ms = engine.latencies(sample, system)
        report["systems"][system] = {
            "scores": summary(scores),
            "minus_bm25": summary({k: scores[k] - base[k] for k in base}),
            "latency_ms": {"p50": round(float(np.percentile(ms, 50)), 1), "p95": round(float(np.percentile(ms, 95)), 1)},
        }
    near = engine.run(sample, "semantic")
    exact_yql = engine.NEAREST.replace("{", "{approximate:false, ", 1)
    exact = engine.run(sample, "semantic", yql=f"select product_id from product where {exact_yql}")
    report["vector_index_overlap@100"] = round(float(np.mean([len(near[q].keys() & exact[q].keys()) / 100 for q in sample])), 4)
    report["note"] = "latency: one client, one node, everything on one 4-core machine"
    OUT.mkdir(exist_ok=True)
    (OUT / "retrieval_dev.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report["systems"].items():
        print(name, r["latency_ms"])
        for k, v in r["scores"].items():
            d = r["minus_bm25"][k]
            print(f"  {k:28} {v['mean']:.4f} {v['ci95']}   vs bm25 {d['mean']:+.4f} {d['ci95']}")
    print(weight, curve, "index overlap", report["vector_index_overlap@100"])


if __name__ == "__main__":
    main()
