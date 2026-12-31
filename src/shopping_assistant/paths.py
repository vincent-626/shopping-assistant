"""Where things live in the repository."""

from pathlib import Path

ROOT = Path(__file__).parents[2]
RAW = ROOT / "data" / "raw"
VECTORS = ROOT / "data" / "vectors"
EMBEDDER = ROOT / "vespa" / "embedders" / "arctic-embed-xs"
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "images"
