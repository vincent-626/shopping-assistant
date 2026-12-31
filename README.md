# ESCI Shopping Assistant

[![CI](https://github.com/vincent-626/esci-shopping-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/vincent-626/esci-shopping-assistant/actions/workflows/ci.yml)

Product search for a conversational shopping assistant, built on [Vespa](https://vespa.ai) and measured on
[Amazon's Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data).

The search engine covers 1,215,854 US products and combines keyword and embedding search.
The reranker and the shopping agent are planned.

## Results

Combining both kinds of search finds more of the right products than either one alone.

![Recall@100 and nDCG@10 for four search systems](docs/images/retrieval.svg)

<!-- results:start -->
| System | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.466 | 0.261 | 0.278 | 0.820 | 6 / 10 ms |
| Semantic (embeddings) | 0.497 | 0.277 | 0.280 | 0.834 | 10 / 12 ms |
| Hybrid, weighted sum | 0.536 | 0.300 | 0.306 | 0.834 | 15 / 31 ms |
| Hybrid, rank fusion | 0.543 | 0.288 | 0.297 | 0.830 | 18 / 33 ms |
<!-- results:end -->

Measured on 2,122 development queries. The official test set has not been used.
The [evaluation report](docs/evaluation.md) covers the method, confidence intervals and limitations.

## Architecture

![Architecture diagram](docs/images/architecture.svg)

## Quick start

You need Docker, [uv](https://docs.astral.sh/uv/), about 30 GB of free disk and 8 GB of memory. No GPU is required.

```bash
./scripts/setup.sh
```

The script downloads the data and the embedding model, starts Vespa, and indexes the catalogue.
On 4 CPU cores this takes about an hour, mostly spent computing embeddings.

Then try a search:

```bash
curl -s localhost:8080/search/ -H 'Content-Type: application/json' -d '{
  "yql": "select product_id, title from product where default contains ({targetHits:100}text(@q)) or ({targetHits:100}nearestNeighbor(embedding, e))",
  "q": "running shoes for flat feet",
  "input.query(e)": "embed(arctic, @q)",
  "ranking.profile": "hybrid",
  "hits": 5
}'
```

To reproduce the results and refresh the tables and chart:

```bash
uv run python -m shopping_assistant.evaluation.run
uv run python -m shopping_assistant.evaluation.report
```

## Repository layout

| Path | Contents |
|---|---|
| `src/shopping_assistant/esci.py` | Dataset loading, cleaning and splits |
| `src/shopping_assistant/indexing/` | Product feed, embeddings and index check |
| `src/shopping_assistant/search/` | Search client |
| `src/shopping_assistant/evaluation/` | Metrics, evaluation run and report generation |
| `vespa/` | Vespa schema, rank profiles and services |
| `benchmarks/` | Embedding model comparison |
| `scripts/setup.sh` | One-command setup |
| `docs/evaluation.md` | Evaluation report |

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Roadmap

- [x] Keyword search baseline
- [x] Embedding and hybrid search
- [ ] Reranker fine-tuned on ESCI labels
- [ ] Shopping agent with search and product-detail tools
- [ ] Conversation evaluation with simulated shoppers
- [ ] Trace logging and A/B testing

## Acknowledgements

- [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) by Reddy et al. (2022), Apache 2.0
- [snowflake-arctic-embed-xs](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) embedding model

## License

The code is released under the [MIT License](LICENSE). The dataset and the embedding model keep their own licenses.
