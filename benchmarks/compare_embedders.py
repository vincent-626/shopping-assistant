"""Compare small CPU embedders on a sample: 500 tune queries, their labelled products and 20k random others.

Each model is a folder in MODELS_DIR with tokenizer.json and model.onnx (int8).

    python benchmarks/compare_embedders.py MODELS_DIR
"""

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from shopping_assistant.esci import catalogue, clean
from shopping_assistant.evaluation.metrics import RERANK, RETRIEVE, ci95, per_query
from shopping_assistant.evaluation.run import load
from shopping_assistant.indexing.embeddings import Embedder

BGE = "Represent this sentence for searching relevant passages: "
MODELS = {  # pooling, query prefix, document prefix
    "minilm": ("mean", "", ""),
    "arctic-xs": ("cls", BGE, ""),
    "arctic-s": ("cls", BGE, ""),
    "bge-small": ("cls", BGE, ""),
    "e5-small": ("mean", "query: ", "passage: "),
}


def fmt(v: np.ndarray) -> str:
    low, high = ci95(v)
    return f"{v.mean():.4f} [{low:.4f}, {high:.4f}]"


def main(models: Path):
    queries, qrels = load("tune")
    keep = sorted(queries)[:500]
    queries, qrels = {q: queries[q] for q in keep}, {q: qrels[q] for q in keep}
    judged = {d for docs in qrels.values() for d in docs}
    us = catalogue().select("product_id", "title")
    corpus = pl.concat([us.filter(pl.col("product_id").is_in(judged)), us.sample(20_000, seed=0)]).unique(
        "product_id", maintain_order=True
    )
    ids = corpus["product_id"].to_list()
    titles = [clean(t) for t in corpus["title"]]
    pos = {d: i for i, d in enumerate(ids)}
    print(f"{len(queries)} queries, {len(ids)} products")
    for name, (pooling, qp, dp) in MODELS.items():
        embed = Embedder(models / name, pooling)
        start = time.time()
        docs = embed([dp + t for t in titles])
        rate = len(ids) / (time.time() - start)
        scores = embed([qp + queries[q] for q in keep]) @ docs.T
        rerank = {q: {d: float(scores[i, pos[d]]) for d in qrels[q]} for i, q in enumerate(keep)}
        top = np.argpartition(-scores, 100, axis=1)[:, :100]
        found = {q: {ids[j]: float(scores[i, j]) for j in top[i]} for i, q in enumerate(keep)}
        nd = per_query(RERANK, qrels, rerank)["ndcg"]
        rc = per_query(RETRIEVE, qrels, found)["recall@100"]
        print(f"{name:10} {rate:5.0f} docs/s  ndcg {fmt(nd)}  recall@100 {fmt(rc)}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
