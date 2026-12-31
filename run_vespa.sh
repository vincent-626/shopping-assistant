#!/usr/bin/env bash
# Start Vespa, deploy the app, feed the US catalogue and then its title embeddings.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=vespa/embedders/arctic-embed-xs
HF=https://huggingface.co/Snowflake/snowflake-arctic-embed-xs/resolve/main
mkdir -p "$MODEL"
[ -f "$MODEL/tokenizer.json" ] || curl -sSfL -o "$MODEL/tokenizer.json" "$HF/tokenizer.json"
[ -f "$MODEL/model.onnx" ] || curl -sSfL -o "$MODEL/model.onnx" "$HF/onnx/model_quantized.onnx"

IMAGE=vespaengine/vespa:8.806.16
docker run -d --name shop-vespa --hostname shop-vespa -p 127.0.0.1:8080:8080 -p 127.0.0.1:19071:19071 \
  -v "$PWD/vespa:/app:ro" -v "$PWD/data:/data:ro" "$IMAGE"
docker exec shop-vespa vespa deploy --wait 300 -t local /app
docker exec shop-vespa vespa feed -t http://localhost:8080 /data/products.jsonl

# The feed command can exit 0 with rejected documents, so compare the counts.
want=$(wc -l < data/products.jsonl)
got=$(curl -s 'http://localhost:8080/search/?yql=select+*+from+product+where+true&hits=0' | grep -oP '"totalCount":\K[0-9]+')
echo "indexed $got of $want products"
[ "$got" = "$want" ]

uv run python -m search_eval.embed vectors
uv run python -m search_eval.embed updates | docker exec -i shop-vespa vespa feed -t http://localhost:8080 -
