"""Metrics. Standard ones come from ir_measures; this file only adapts them."""

import ir_measures
import numpy as np
from ir_measures import Judged, nDCG, R

EXACT = 100
RERANK = {"ndcg": nDCG, "ndcg@10": nDCG @ 10}
RETRIEVE = {
    "recall@100": R(rel=EXACT) @ 100,  # share of known Exact products found
    "ndcg@10": nDCG @ 10,  # unjudged counts as irrelevant: a lower bound
    "judged@10": Judged @ 10,  # how much of the top 10 has a label at all
}

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def per_query(measures: dict, qrels: Qrels, run: Run) -> dict[str, np.ndarray]:
    """One value per judged query, in sorted query order. A query with no results scores 0."""
    order = {q: i for i, q in enumerate(sorted(qrels))}
    names = {m: n for n, m in measures.items()}
    out = {n: np.zeros(len(order)) for n in measures}
    run = {q: docs for q, docs in run.items() if docs}  # Judged@k divides by zero on an empty list
    for m in ir_measures.iter_calc(list(measures.values()), qrels, run):
        out[names[m.measure]][order[m.query_id]] = m.value
    return out


def condensed(qrels: Qrels, run: Run) -> Run:
    """Drop unjudged products, so that only labelled ones are compared."""
    return {q: {d: s for d, s in docs.items() if d in qrels[q]} for q, docs in run.items()}


def ci95(values: np.ndarray, samples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Bootstrap interval over queries. Pass paired differences to compare two systems."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(samples)]
    return tuple(np.percentile(means, [2.5, 97.5]))
