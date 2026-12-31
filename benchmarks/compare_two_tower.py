"""Compare the original and the fine-tuned embedding model by exact search over the full catalogue, on dev.

Expects title vectors of each model, in catalogue order, in VECTORS_DIR/NAME/*.npy, as written by
shopping_assistant.indexing.embeddings, and the models in MODELS_DIR/NAME.

    python benchmarks/compare_two_tower.py MODELS_DIR VECTORS_DIR
"""

import sys
from pathlib import Path

import numpy as np

from shopping_assistant.esci import catalogue
from shopping_assistant.evaluation.metrics import RETRIEVE, ci95, per_query
from shopping_assistant.evaluation.run import load
from shopping_assistant.indexing.embeddings import Embedder

PREFIX = "Represent this sentence for searching relevant passages: "
BASE, TUNED = "arctic-xs", "arctic-xs-esci"


def best_100(queries: np.ndarray, files: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Scores and catalogue positions of the 100 nearest titles per query."""
    scores = np.empty((len(queries), 0), np.float32)
    places = np.empty((len(queries), 0), np.int64)
    for f in files:
        part = queries @ np.load(f).T
        top = np.argpartition(-part, 100, axis=1)[:, :100]
        scores = np.hstack([scores, np.take_along_axis(part, top, 1)])
        places = np.hstack([places, top + int(f.stem)])
        keep = np.argsort(-scores, axis=1)[:, :100]
        scores, places = np.take_along_axis(scores, keep, 1), np.take_along_axis(places, keep, 1)
    return scores, places


def main(models: Path, vectors: Path):
    queries, qrels = load("dev")
    keys = sorted(qrels)
    ids = np.array(catalogue()["product_id"].to_list())
    results = {}
    for name in (BASE, TUNED):
        embedded = Embedder(models / name)([PREFIX + queries[q] for q in keys])
        scores, places = best_100(embedded, sorted((vectors / name).glob("*.npy")))
        run = {q: dict(zip(ids[places[i]].tolist(), scores[i].tolist(), strict=True)) for i, q in enumerate(keys)}
        results[name] = per_query(RETRIEVE, qrels, run)
        for metric, v in results[name].items():
            low, high = ci95(v - results[BASE][metric])
            print(f"{name:16} {metric:12} {v.mean():.4f}  minus original [{low:+.4f}, {high:+.4f}]", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
