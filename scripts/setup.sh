#!/usr/bin/env bash
# Build the search service from nothing: data, model, Vespa, products, embeddings.
# Needs Docker, uv, about 30 GB of disk and 8 GB of memory. Finished downloads and vectors are reused.
set -euo pipefail
cd "$(dirname "$0")/.."

VESPA_IMAGE=vespaengine/vespa:8.806.16
CONTAINER=shop-vespa
ESCI=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset
MODEL=https://huggingface.co/Snowflake/snowflake-arctic-embed-xs/resolve/main

fetch() {  # fetch URL FILE
  [ -f "$2" ] && return
  mkdir -p "$(dirname "$2")"
  curl -fSL --retry 3 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

feed() { docker exec -i "$CONTAINER" vespa feed -t http://localhost:8080 -; }

echo "== Data and model"
fetch "$ESCI/shopping_queries_dataset_examples.parquet" data/raw/examples.parquet
fetch "$ESCI/shopping_queries_dataset_products.parquet" data/raw/products.parquet
if command -v sha256sum >/dev/null; then sha256sum -c scripts/esci.sha256
else shasum -a 256 -c scripts/esci.sha256; fi  # older macOS has no sha256sum
fetch "$MODEL/tokenizer.json" vespa/embedders/arctic-embed-xs/tokenizer.json
fetch "$MODEL/onnx/model_quantized.onnx" vespa/embedders/arctic-embed-xs/model.onnx

echo "== Vespa"
docker run -d --name "$CONTAINER" --hostname "$CONTAINER" \
  -p 127.0.0.1:8080:8080 -p 127.0.0.1:19071:19071 -v "$PWD/vespa:/app:ro" "$VESPA_IMAGE"
docker exec "$CONTAINER" vespa deploy --wait 300 -t local /app

echo "== Products"
uv run python -m shopping_assistant.indexing.products | feed

echo "== Embeddings"
uv run python -m shopping_assistant.indexing.embeddings vectors
uv run python -m shopping_assistant.indexing.embeddings updates | feed

# The feed command can succeed with rejected documents, so count what is searchable.
uv run python -m shopping_assistant.indexing.verify
