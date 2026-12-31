"""ESCI loading and splits (US English, reduced "Task 1" version)."""

import hashlib
import html
import json
import re
from pathlib import Path

import polars as pl

RAW = Path(__file__).parent.parent / "data" / "raw"
FEED = RAW.parent / "products.jsonl"
FIELDS = ["title", "description", "bullets", "brand", "color"]
SOURCE = ["product_title", "product_description", "product_bullet_point", "product_brand", "product_color"]

# Paper gains (E=1, S=0.1, C=0.01, I=0) times 100, because trec_eval needs integers.
# nDCG with linear gains does not change under scaling. Amazon's released code swaps S and C.
GAIN = {"E": 100, "S": 10, "C": 1, "I": 0}

_TAG = re.compile(r"<[^>]{1,200}>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufdd0-\ufdef\ufffe\uffff]")


def split_of(query_id: int, official: str) -> str:
    """Official test stays sealed. Official train is divided by query: 10% dev, 10% tune, 80% train."""
    if official == "test":
        return "test"
    bucket = int(hashlib.sha256(str(query_id).encode()).hexdigest(), 16) % 10
    return {0: "dev", 1: "tune"}.get(bucket, "train")


def judgements(split: str) -> pl.DataFrame:
    df = pl.read_parquet(
        RAW / "examples.parquet",
        columns=["query_id", "query", "product_id", "product_locale", "esci_label", "small_version", "split"],
    ).filter((pl.col("product_locale") == "us") & (pl.col("small_version") == 1))
    ids = df.select("query_id", "split").unique()
    keep = [q for q, s in ids.iter_rows() if split_of(q, s) == split]
    return (
        df.filter(pl.col("query_id").is_in(keep))
        .with_columns(pl.col("esci_label").replace_strict(GAIN).alias("gain"))
        .select("query_id", "query", "product_id", "gain")
    )


def clean(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(_CONTROL.sub(" ", html.unescape(_TAG.sub(" ", text))).split())


def write_feed() -> int:
    df = pl.scan_parquet(RAW / "products.parquet").filter(pl.col("product_locale") == "us")
    n = 0
    with FEED.open("w") as f:
        for pid, *values in df.select("product_id", *SOURCE).collect().iter_rows():
            fields = {k: c for k, v in zip(FIELDS, values) if (c := clean(v))}
            doc = {"put": f"id:shop:product::{pid}", "fields": {"product_id": pid, **fields}}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    print(f"wrote {write_feed()} products to {FEED}")
