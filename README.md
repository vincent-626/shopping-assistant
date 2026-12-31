# ESCI Shopping Assistant

[![CI](https://github.com/vincent-626/esci-shopping-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/vincent-626/esci-shopping-assistant/actions/workflows/ci.yml)

A conversational shopping assistant with its own product search, built on [Vespa](https://vespa.ai) and
language models through [OpenRouter](https://openrouter.ai), and measured on
[Amazon's Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data).

- **Search** over 1,215,854 US products: keywords and embeddings find candidates, and a reranker
  trained on ESCI orders them. Everything runs on a CPU.
- **Assistant** that asks, searches and compares in a chat, and only recommends products the search returned.
- **Evaluation** of both parts: search against human labels, and conversations against simulated shoppers.
- **Improvement loop:** conversation log, ratings, A/B tests, and a list of failures to turn into new tests.

## Results

Searching by keyword and by meaning together finds more of the right products than either one alone, and the reranker
puts the best ones first.

![Recall@100 and nDCG@10 for each search system](docs/images/retrieval.svg)

<!-- test:start -->
| System | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.473 | 0.257 | 0.269 | 0.824 | 5 / 7 ms |
| Semantic (embeddings) | 0.489 | 0.261 | 0.266 | 0.833 | 10 / 11 ms |
| Hybrid, weighted sum | 0.531 | 0.287 | 0.293 | 0.835 | 13 / 19 ms |
| Hybrid, rank fusion | 0.538 | 0.279 | 0.287 | 0.832 | 14 / 21 ms |
| Hybrid + reranker | 0.531 | 0.312 | 0.295 | 0.859 | 96 / 120 ms |
<!-- test:end -->

Measured on the 8,956 queries of the official ESCI test set, scored once at the end.
The [evaluation report](docs/evaluation.md) covers the method, confidence intervals and limitations.

The assistant passed 44 of 45 basic conversations and 57 of 62 harder ones, with vague shoppers, typos and misleading
listings. Each ran once, and none contained an invented product or price.
[How it is tested](docs/assistant.md) explains the checks, compares two models and shows how far to trust the judge.

## Architecture

![Architecture diagram](docs/images/architecture.svg)

## Quick start

You need Docker, [uv](https://docs.astral.sh/uv/), about 30 GB of free disk and 8 GB of memory. No GPU is required.

```bash
./scripts/setup.sh
```

The script downloads the data and the embedding model, starts Vespa, and indexes the catalogue.
On 4 CPU cores this takes about an hour, mostly spent computing embeddings.

To chat with the assistant, set an [OpenRouter API key](https://openrouter.ai/settings/keys) and open
<http://localhost:8000>. Each message costs money, about 1 US cent.

```bash
export OPENROUTER_API_KEY=...
uv run uvicorn shopping_assistant.online.app:app
```

The assistant uses GPT-6.2 Sol. Set `ASSISTANT_MODEL` to try another model, such as `anthropic/claude-sonnet-5.6`.

Search also works without the assistant:

```bash
curl -s localhost:8080/search/ -H 'Content-Type: application/json' -d '{
  "yql": "select product_id, title from product where default contains ({targetHits:100}text(@q)) or ({targetHits:100}nearestNeighbor(embedding, e))",
  "q": "running shoes for flat feet",
  "input.query(e)": "embed(arctic, @q)",
  "input.query(q_tokens)": "embed(tokenizer, @q)",
  "ranking.profile": "reranked",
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
| `src/shopping_assistant/search/` | Search for the evaluation and for the assistant |
| `src/shopping_assistant/training/` | Training of the reranker, and the embedding experiment |
| `src/shopping_assistant/llm.py` | Language model access, model choice and cost |
| `src/shopping_assistant/agent/` | The assistant and its tools |
| `src/shopping_assistant/online/` | Chat page and API, conversation log, A/B tests |
| `src/shopping_assistant/evaluation/` | Search evaluation and report generation |
| `src/shopping_assistant/evaluation/conversation/` | Conversation tests |
| `vespa/` | Vespa schema, rank profiles, services and trained reranker |
| `benchmarks/` | Embedding model comparison and judge audit |
| `scripts/setup.sh` | One-command setup |
| `scripts/train.sh` | Retrains the reranker |
| `docs/evaluation.md` | Search evaluation report |
| `docs/assistant.md` | How the assistant works and is tested |

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

## Roadmap

- [x] Keyword, embedding and hybrid search
- [x] Reranker trained on ESCI labels
- [x] Shopping assistant with search and product-detail tools
- [x] Conversation log, ratings and A/B testing
- [ ] Embedding model trained on its own search mistakes
- [x] Conversation tests with the live model
- [ ] Three runs per conversation, to measure consistency

## Acknowledgements

- [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) by Reddy et al. (2022), Apache 2.0
- [snowflake-arctic-embed-xs](https://huggingface.co/Snowflake/snowflake-arctic-embed-xs) embedding model by Snowflake,
  Apache 2.0
- [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) cross-encoder by
  Sentence Transformers, fine-tuned here, Apache 2.0

## License

The code is released under the [MIT License](LICENSE). The dataset and both models are under Apache 2.0,
including the fine-tuned reranker in `vespa/rerankers/`.
