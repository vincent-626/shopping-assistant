#!/usr/bin/env bash
# Retrain the reranker. Not needed for setup: the trained model is in the repository.
# Needs the ESCI data from scripts/setup.sh. Takes about 70 minutes on 4 CPU cores and resumes if interrupted.
set -euo pipefail
cd "$(dirname "$0")/.."

fetch() {  # fetch REPOSITORY DIRECTORY
  mkdir -p "$2"
  for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
    [ -f "$2/$f" ] && continue
    curl -fSL --retry 3 -o "$2/$f.part" "https://huggingface.co/$1/resolve/main/$f"
    mv "$2/$f.part" "$2/$f"
  done
}

fetch cross-encoder/ms-marco-MiniLM-L6-v2 data/base/ce-l6

train() { PYTHONPATH=src uv run --no-project --with-requirements scripts/train-requirements.txt python -m "$@"; }
train shopping_assistant.training.cross_encoder
train shopping_assistant.training.export cross_encoder

echo "Deploy it with: docker exec shop-vespa vespa deploy --wait 300 -t local /app"
