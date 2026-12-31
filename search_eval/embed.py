"""Embed product titles offline and send them to Vespa as partial updates.

Batches on the CPU are several times faster than embedding one document at a time while feeding.
Vespa embeds the queries itself, with the same model files.

    python -m search_eval.embed vectors                     # resumable, about 40 min on 4 cores
    python -m search_eval.embed updates | docker exec -i shop-vespa vespa feed -t http://localhost:8080 -
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import polars as pl
from tokenizers import Padding, Tokenizer, Truncation

from .data import RAW, clean

MODEL = Path(__file__).parent.parent / "vespa" / "embedders" / "arctic-embed-xs"
VECTORS = RAW.parent / "vectors"
CHUNK = 20_000
DIM = 384


class Embedder:
    def __init__(self, path: Path = MODEL, pooling: str = "cls"):
        tok = Tokenizer.from_file(path / "tokenizer.json")
        tok.truncation, tok.padding = Truncation(128), Padding()
        self.tok = tok.compile()
        self.net = ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.net.get_inputs()}
        self.pooling = pooling

    def __call__(self, texts: list[str], batch: int = 32) -> np.ndarray:
        """Unit-length vectors, in the order of `texts`. Similar lengths share a batch to limit padding."""
        order = np.argsort([len(t) for t in texts])
        out = None
        for i in range(0, len(texts), batch):
            idx = order[i : i + batch]
            enc = self.tok.encode_batch([texts[j] for j in idx])
            mask = np.array([e.attention_mask for e in enc], np.int64)
            feed = {
                "input_ids": np.array([e.ids for e in enc], np.int64),
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(mask),
            }
            h = self.net.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            v = h[:, 0] if self.pooling == "cls" else (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out = np.zeros((len(texts), v.shape[1]), np.float32) if out is None else out
            out[idx] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out


def catalogue() -> pl.DataFrame:
    return pl.read_parquet(
        RAW / "products.parquet", columns=["product_id", "product_title", "product_locale"]
    ).filter(pl.col("product_locale") == "us")


def bfloat16_hex(v: np.ndarray) -> str:
    """Vespa's compact tensor format: big-endian bfloat16, rounded to nearest."""
    bits = v.astype(np.float32).view(np.uint32)
    return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(">u2")).tobytes().hex()


def write_vectors():
    VECTORS.mkdir(exist_ok=True)
    titles = catalogue()["product_title"].to_list()
    embed = Embedder()
    for start in range(0, len(titles), CHUNK):
        path = VECTORS / f"{start:08}.npy"
        if path.exists():
            continue
        t = time.time()
        part = embed([clean(x) for x in titles[start : start + CHUNK]])
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, part)
        tmp.rename(path)
        print(f"{start + len(part)}/{len(titles)} {len(part) / (time.time() - t):.0f}/s", flush=True)


def write_updates():
    ids = catalogue()["product_id"].to_list()
    files = sorted(VECTORS.glob("*.npy"))
    done = 0
    for path in files:
        start = int(path.stem)
        assert start == done, f"missing chunk before {path}"
        part = np.load(path)
        done += len(part)
        for pid, v in zip(ids[start:done], part):
            update = {"embedding": {"assign": {"values": bfloat16_hex(v)}}}
            sys.stdout.write(json.dumps({"update": f"id:shop:product::{pid}", "fields": update}) + "\n")
    assert done == len(ids), f"{done} vectors for {len(ids)} products"


if __name__ == "__main__":
    {"vectors": write_vectors, "updates": write_updates}[sys.argv[1]]()
