# Retrieval evaluation

## Summary

All numbers here are from the official test set, which was scored once, after every choice was made.

- **The reranker orders results best.** It raises nDCG@10 from 0.287 to 0.312 compared with the same search without it
  (+0.025, 95% interval +0.021 to +0.028). A search then takes about 96 ms instead of 13 ms.
- **Keywords and embeddings together find more than either alone.** Hybrid search finds 53% of the known exact matches
  in its first 100 results, against 47% for keywords and 49% for embeddings.
- **Almost half of the known exact matches are still missing** from the first 100 results. Finding more candidates has
  the most room to improve.

![Recall@100 and nDCG@10 for each search system](images/retrieval.svg)

*Official test set, 8,956 queries. Dots are means and bars are 95% confidence intervals. The dashed line is the keyword
baseline.*

## Results on the official test set

The reranker only reorders the first 50 results, so its recall@100 is that of the hybrid search it starts from.

<!-- test:start -->
| System | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.473 | 0.257 | 0.269 | 0.824 | 5 / 7 ms |
| Semantic (embeddings) | 0.489 | 0.261 | 0.266 | 0.833 | 10 / 11 ms |
| Hybrid, weighted sum | 0.531 | 0.287 | 0.293 | 0.835 | 13 / 19 ms |
| Hybrid, rank fusion | 0.538 | 0.279 | 0.287 | 0.832 | 14 / 21 ms |
| Hybrid + reranker | 0.531 | 0.312 | 0.295 | 0.859 | 96 / 120 ms |
<!-- test:end -->

## Results on the development set

These results guided the choices.

<!-- results:start -->
| System | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.471 | 0.262 | 0.280 | 0.820 | 5 / 8 ms |
| Semantic (embeddings) | 0.500 | 0.278 | 0.280 | 0.834 | 10 / 11 ms |
| Hybrid, weighted sum | 0.542 | 0.301 | 0.308 | 0.834 | 12 / 16 ms |
| Hybrid, rank fusion | 0.543 | 0.288 | 0.297 | 0.830 | 15 / 20 ms |
| Hybrid + reranker | 0.540 | 0.325 | 0.304 | 0.861 | 96 / 114 ms |
<!-- results:end -->

The differences below are computed per query, with 95% confidence intervals. An interval that excludes zero indicates
a real difference on this query set.

<!-- differences:start -->
| Compared with keyword search | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products |
|---|---:|---:|---:|---:|
| Semantic (embeddings) | +0.028 [+0.016, +0.040] | +0.016 [+0.008, +0.024] | -0.000 [-0.008, +0.008] | +0.013 [+0.009, +0.017] |
| Hybrid, weighted sum | +0.070 [+0.060, +0.081] | +0.039 [+0.032, +0.046] | +0.028 [+0.021, +0.035] | +0.014 [+0.010, +0.018] |
| Hybrid, rank fusion | +0.072 [+0.063, +0.082] | +0.026 [+0.021, +0.032] | +0.017 [+0.011, +0.023] | +0.010 [+0.007, +0.013] |
| Hybrid + reranker | +0.069 [+0.058, +0.079] | +0.063 [+0.055, +0.071] | +0.023 [+0.015, +0.032] | +0.040 [+0.035, +0.045] |
<!-- differences:end -->

Latency was measured with one client, with all services on a single 4-core machine. Use it to compare the systems
with each other, not to predict production latency.

## Systems

| System | How it finds products | How it orders them |
|---|---|---|
| Keyword (BM25) | Words in any text field | BM25 on the title |
| Semantic (embeddings) | 100 nearest title embeddings | Cosine similarity |
| Hybrid, weighted sum | Both | Cosine plus a small weight on BM25 |
| Hybrid, rank fusion | Both | Reciprocal rank fusion |
| Hybrid + reranker | Both | Weighted sum, then a cross-encoder orders the best 50 |

Embeddings come from `snowflake-arctic-embed-xs` (384 dimensions, int8), computed on product titles only.
The reranker builds on the weighted sum. On the test set the weighted sum beats rank fusion on nDCG@10 (+0.008, +0.006
to +0.011), and rank fusion finds slightly more exact matches (recall@100 +0.007, +0.004 to +0.010).
The BM25 weight was chosen on a separate set of tuning queries.

The reranker is `ms-marco-MiniLM-L6-v2`, fine-tuned for one epoch on the training queries. It reads the query and the
product title together. The loss compares the products of one query with each other, with the ESCI gains as targets.
It runs as int8 with 48 tokens per pair, on the search node, with 4 threads per search.

## Method

### Data

The evaluation uses the US English part of the reduced ("Task 1") version of ESCI. Its 20,888 official training queries
are divided by query ID, so no query appears in two sets.

| Set | Queries | Use |
|---|---:|---|
| Train | 16,658 | Training the reranker |
| Tune | 2,108 | Choosing settings |
| Development | 2,122 | Comparing systems and deciding what to keep |
| Official test | 8,956 | One final run, after every choice was made |

### Metrics

- **Recall@100:** the share of products labelled Exact that appear in the first 100 results.
- **nDCG@10:** the quality of the first ten results. Products without a label count as irrelevant.
- **Judged@10:** the share of the first ten results that have a label.
- **nDCG, labelled products:** how well a system orders only the labelled products of each query.

nDCG uses the gains from the ESCI paper: Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0.
[Al Ghossein et al. (2024)](https://arxiv.org/abs/2405.15190) report that Amazon's released code swaps the Substitute
and Complement values, so scores computed with that code are not comparable.

Confidence intervals come from 2,000 bootstrap samples over queries.

## Design decisions

**Embedding model.** Five small models were compared on 500 tuning queries and 29,717 products, using the int8 versions
on CPU. Their quality intervals overlap, so the choice came down to speed.

| Model | Products/s | nDCG, labelled products | Recall@100 (sample) |
|---|---:|---:|---:|
| **arctic-embed-xs** | 535 | 0.829 | 0.784 |
| all-MiniLM-L6-v2 | 530 | 0.817 | 0.751 |
| arctic-embed-s | 263 | 0.823 | 0.759 |
| bge-small-en-v1.5 | 262 | 0.828 | 0.792 |
| e5-small-v2 | 232 | 0.831 | 0.787 |

**Vector index depth.** With default settings, the approximate index returned 77% of the results of an exact search on
400 tuning queries. Exploring 1,000 more candidates raised this to 95% and added about 2 ms per hybrid query.

**How much the reranker reads.** On tuning queries, shortening its input from 64 to 48 tokens changed nDCG on labelled
products by −0.002 (95% interval −0.006 to +0.002), and int8 weights cost another 0.002. It reads 50 products because
50 ordered the labelled products in the first ten better than 25 did (+0.007, +0.002 to +0.012), and time grows with
every product. Running it on the search node took 112 ms per search, against 385 ms on the container node.

**Title-only ranking for BM25.** Adding weights for bullet points, brand and colour changed nDCG on labelled products
by +0.002 (95% interval 0.000 to +0.005) and lowered nDCG@10 in the full catalogue by 0.012. The simpler version was kept.

## Rewriting queries

Claude Haiku 5.5 rewrote every development query in two ways. Differences are against the normal hybrid search with the
reranker, with 95% intervals:

| Searching for | Recall@100 | nDCG@10 |
|---|---:|---:|
| The query with typos fixed | +0.015 [+0.010, +0.020] | +0.009 [+0.005, +0.012] |
| The fixed query plus up to 4 likely title words | −0.030 [−0.040, −0.019] | −0.027 [−0.035, −0.019] |

Fixing typos changed 227 of 2,122 queries, and recall@100 rose by 0.15 on those. Added words made the results worse. The
search does not include typo correction: a model call takes seconds, and the assistant already writes its queries without
typos. For a plain search box it would be worth adding, for example with a dictionary made from product titles.

## What did not help

**Fine-tuned embeddings.** The embedding model was trained for four epochs on the training queries, with labelled
Irrelevant and Complement products as hard negatives. On a sample of 25,000 products it found more exact matches
(recall@100 +0.020, 95% interval +0.008 to +0.031). In the full catalogue, with exact vector search, it did not
(−0.001, −0.009 to +0.007), and nDCG@10 fell by 0.010 (−0.017 to −0.004). The original model stays. A likely reason is
that the training negatives are much easier than the closest of 1.2 million products. Negatives taken from
the model's own search results are the next thing to try.

**A light ranker before the reranker.** Gradient-boosted trees on ten text-match and embedding features reordered the
candidates of both searches, fetched 1,000 deep. The best 50 did not contain clearly more exact matches (recall@50
+0.003, −0.010 to +0.016, on 527 tuning queries), so the extra stage was removed.

**Shorter queries from the assistant.** The assistant searches with about 6 words. Cutting its queries after 5 or 6 words
did not clearly find more exact matches: in the first 8 results, 48% of the searches had one instead of 45% (difference
+0.04, −0.02 to +0.10, on 68 recorded needs). Cutting after 3 words was clearly worse (−0.11, −0.20 to −0.02).

## Limitations

- **Sparse labels.** Only about 3 in 10 of the first ten results have a label. nDCG@10 is therefore a lower bound,
  and it favours systems similar to the one that produced the labelled products.
- **Titles only.** The embeddings and the reranker do not use descriptions or bullet points.
- **US English only.** The Spanish and Japanese parts of ESCI are not covered.
- **No large models.** Larger embedding models and rerankers were not tested because they are too slow without a GPU.
