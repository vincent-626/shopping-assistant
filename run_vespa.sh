#!/usr/bin/env bash
# Start Vespa, deploy the app and feed the US catalogue.
set -euo pipefail
cd "$(dirname "$0")"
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
