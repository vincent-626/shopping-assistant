"""Tune the hybrid weight on `tune`, then compare systems on `dev`.

With --split test, score the official test split once, with everything already fixed.
"""

import argparse
import json

import numpy as np
import polars as pl

from ..esci import judgements
from ..paths import RESULTS
from ..search import client
from .metrics import RERANK, RETRIEVE, ci95, condensed, per_query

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
    feats = client.run(queries, "hybrid", {q: list(d) for q, d in qrels.items()}, features=True)
    curve = {}
    for w in GRID:
        run = {q: {d: w * f["bm25(title)"] + f["cosine"] for d, f in docs.items()} for q, docs in feats.items()}
        curve[w] = round(float(per_query(RERANK, qrels, run)["ndcg"].mean()), 4)
    return max(curve, key=curve.get), curve


def evaluate(system: str, queries: dict, qrels: dict, **extra) -> dict[str, np.ndarray]:
    # Here the reranker must order every labelled product, not only the best 50.
    everything = {"ranking.rerankCount": 1000} if system == "reranked" else {}
    rerank = client.run(queries, system, {q: list(d) for q, d in qrels.items()}, **extra, **everything)
    found = client.run(queries, system, **extra)
    out = {f"rerank {k}": v for k, v in per_query(RERANK, qrels, rerank).items()}
    out |= {f"catalogue {k}": v for k, v in per_query(RETRIEVE, qrels, found).items()}
    short = per_query({"n": RETRIEVE["ndcg@10"]}, qrels, condensed(qrels, found))["n"]
    return out | {"catalogue condensed ndcg@10": short}


def summary(values: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, v in values.items():
        low, high = ci95(v)
        out[name] = {"mean": round(float(v.mean()), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}
    return out


def minus(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    """Paired differences, query by query."""
    return summary({k: a[k] - b[k] for k in a})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    split = parser.parse_args().split
    if split == "dev":
        weight, curve = tune()
    else:
        dev = json.loads((RESULTS / "retrieval_dev.json").read_text())
        weight, curve = dev["hybrid_w_bm25"], dev["tuning_curve"]
    queries, qrels = load(split)
    sample = dict(list(queries.items())[:320])
    report = {"split": split, "queries": len(queries), "hybrid_w_bm25": weight, "tuning_curve": curve, "systems": {}}
    scores: dict[str, dict] = {}
    for system in client.SYSTEMS:
        extra = {} if system in ("bm25", "semantic") else {"input.query(w_bm25)": weight}
        scores[system] = evaluate(system, queries, qrels, **extra)
        ms = client.latencies(sample, system)
        report["systems"][system] = {
            "scores": summary(scores[system]),
            "minus_bm25": minus(scores[system], scores["bm25"]),
            "latency_ms": {
                "p50": round(float(np.percentile(ms, 50)), 1),
                "p95": round(float(np.percentile(ms, 95)), 1),
            },
        }
        print(system, report["systems"][system]["latency_ms"], flush=True)
        for k, v in report["systems"][system]["scores"].items():
            d = report["systems"][system]["minus_bm25"][k]
            print(f"  {k:28} {v['mean']:.4f} {v['ci95']}   vs bm25 {d['mean']:+.4f} {d['ci95']}", flush=True)
    report["hybrid_minus_rrf"] = minus(scores["hybrid"], scores["hybrid_rrf"])
    report["reranked_minus_hybrid"] = minus(scores["reranked"], scores["hybrid"])
    near = client.run(sample, "semantic")
    exact = client.run(sample, "semantic", yql=f"select product_id from product where {client.EXACT_NEAREST}")
    overlap = np.mean([len(near[q].keys() & exact[q].keys()) / 100 for q in sample])
    report["vector_index_overlap@100"] = round(float(overlap), 4)
    report["note"] = "latency: one client, one node, everything on one 4-core machine"
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"retrieval_{split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(weight, curve, "index overlap", report["vector_index_overlap@100"])


if __name__ == "__main__":
    main()
