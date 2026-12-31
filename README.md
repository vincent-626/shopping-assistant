# Shopping assistant

Step 1 of the build: a measured keyword-search baseline on Amazon's ESCI data, running on Vespa.
The architecture diagram is in `docs/index.html`.

## Run it

Download `shopping_queries_dataset_{examples,products}.parquet` from
[amazon-science/esci-data](https://github.com/amazon-science/esci-data) (Git LFS) to
`data/raw/examples.parquet` and `data/raw/products.parquet`. Then:

    uv sync
    uv run python -m search_eval.data      # write the feed file
    ./run_vespa.sh                         # start, deploy, index 1.2M products (about 8 min on 4 cores)
    uv run pytest
    uv run python -m search_eval.evaluate  # about 1 min, writes results/bm25_dev.json

## How search is evaluated

- **Data:** US English, reduced "Task 1" version. Official train is split by query into train, tune and dev.
  The official test split is not scored during development.
- **Reranking score:** nDCG over each query's labelled products, with the paper's gains (E 1, S 0.1, C 0.01, I 0).
  Amazon's released code swaps S and C, so numbers made with it are not comparable.
- **Catalogue score:** search over all 1,215,854 US products. Recall@100 counts known Exact products.
  Most products found have no label, so read nDCG@10 with judged@10 beside it. The condensed score ignores unlabelled products.
- **Comparisons:** paired bootstrap 95% intervals over queries. Keep a change only if the interval excludes zero.

## Vespa disk limit

`vespa/services.xml` raises the disk limit to 92% for local containers. Remove that in production.
