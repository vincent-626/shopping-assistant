"""Compare small CPU embedders on a sample: 500 tune queries, their labelled products and 20k random others.

Usage: python -m experiments.screen_embedders MODELS_DIR
"""

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from search_eval.data import RAW, clean
from search_eval.embed import Embedder
from search_eval.evaluate import load
from search_eval.metrics import RERANK, RETRIEVE, ci95, per_query

BGE = "Represent this sentence for searching relevant passages: "
MODELS = {  # pooling, query prefix, document prefix
    "minilm": ("mean", "", ""),
    "arctic-xs": ("cls", BGE, ""),
    "arctic-s": ("cls", BGE, ""),
    "bge-small": ("cls", BGE, ""),
    "e5-small": ("mean", "query: ", "passage: "),
}


def main(models: Path):
    queries, qrels = load("tune")
    keep = sorted(queries)[:500]
    queries, qrels = {q: queries[q] for q in keep}, {q: qrels[q] for q in keep}
    judged = {d for docs in qrels.values() for d in docs}
    us = pl.read_parquet(RAW / "products.parquet", columns=["product_id", "product_title", "product_locale"]).filter(
        pl.col("product_locale") == "us"
    )
    corpus = pl.concat([us.filter(pl.col("product_id").is_in(judged)), us.sample(20_000, seed=0)]).unique("product_id", maintain_order=True)
    ids = corpus["product_id"].to_list()
    titles = [clean(t) for t in corpus["product_title"]]
    pos = {d: i for i, d in enumerate(ids)}
    print(f"{len(queries)} queries, {len(ids)} products")
    for name, (pooling, qp, dp) in MODELS.items():
        embed = Embedder(models / name, pooling)
        start = time.time()
        docs = embed([dp + t for t in titles])
        rate = len(ids) / (time.time() - start)
        scores = embed([qp + queries[q] for q in keep]) @ docs.T
        rerank = {q: {d: float(scores[i, pos[d]]) for d in qrels[q]} for i, q in enumerate(keep)}
        found = {q: {ids[j]: float(scores[i, j]) for j in np.argpartition(-scores[i], 100)[:100]} for i, q in enumerate(keep)}
        nd = per_query(RERANK, qrels, rerank)["ndcg"]
        rc = per_query(RETRIEVE, qrels, found)["recall@100"]
        fmt = lambda v: f"{v.mean():.4f} [{ci95(v)[0]:.4f}, {ci95(v)[1]:.4f}]"
        print(f"{name:10} {rate:5.0f} docs/s  ndcg {fmt(nd)}  recall@100 {fmt(rc)}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
