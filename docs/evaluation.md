# Retrieval evaluation

## Summary

- **Hybrid search is the best approach measured.** Both hybrid variants beat keyword search and embedding search
  on recall@100 and nDCG@10.
- **The two hybrid variants trade places.** The weighted sum orders the first ten results better (nDCG@10 +0.012,
  95% interval +0.008 to +0.016). Rank fusion finds slightly more exact matches (recall@100 +0.006, +0.001 to +0.012).
- **Almost half of the known exact matches are still missing** from the first 100 results, so retrieval still has
  the most room to improve.

![Recall@100 and nDCG@10 for four search systems](images/retrieval.svg)

*Dots are means and bars are 95% confidence intervals. The dashed line is the keyword baseline.*

## Results

<!-- results:start -->
| System | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products | Latency p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Keyword (BM25) | 0.466 | 0.261 | 0.278 | 0.820 | 6 / 10 ms |
| Semantic (embeddings) | 0.497 | 0.277 | 0.280 | 0.834 | 10 / 12 ms |
| Hybrid, weighted sum | 0.536 | 0.300 | 0.306 | 0.834 | 15 / 31 ms |
| Hybrid, rank fusion | 0.543 | 0.288 | 0.297 | 0.830 | 18 / 33 ms |
<!-- results:end -->

The differences below are computed per query, with 95% confidence intervals. An interval that excludes zero indicates
a real difference on this query set.

<!-- differences:start -->
| Compared with keyword search | Recall@100 | nDCG@10 | Judged@10 | nDCG, labelled products |
|---|---:|---:|---:|---:|
| Semantic (embeddings) | +0.032 [+0.019, +0.044] | +0.016 [+0.008, +0.024] | +0.002 [-0.007, +0.010] | +0.013 [+0.009, +0.018] |
| Hybrid, weighted sum | +0.071 [+0.060, +0.081] | +0.039 [+0.032, +0.046] | +0.028 [+0.021, +0.035] | +0.014 [+0.010, +0.018] |
| Hybrid, rank fusion | +0.077 [+0.068, +0.086] | +0.027 [+0.022, +0.033] | +0.019 [+0.013, +0.025] | +0.010 [+0.007, +0.013] |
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

Embeddings come from `snowflake-arctic-embed-xs` (384 dimensions, int8), computed on product titles only.
The BM25 weight was chosen on a separate set of tuning queries.

## Method

### Data

The evaluation uses the US English part of the reduced ("Task 1") version of ESCI. Its 20,888 official training queries
are divided by query ID, so no query appears in two sets.

| Set | Queries | Use |
|---|---:|---|
| Train | 16,658 | Reserved for the reranker |
| Tune | 2,108 | Choosing settings |
| Development | 2,122 | Results in this report |
| Official test | 8,956 | Reserved for a final check |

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

**Title-only ranking for BM25.** Adding weights for bullet points, brand and colour changed nDCG on labelled products
by +0.002 (95% interval 0.000 to +0.005) and lowered nDCG@10 in the full catalogue by 0.012. The simpler version was kept.

## Limitations

- **Sparse labels.** Only about 3 in 10 of the first ten results have a label. nDCG@10 is therefore a lower bound,
  and it favours systems similar to the one that produced the labelled products.
- **Titles only.** Embeddings do not use descriptions or bullet points.
- **US English only.** The Spanish and Japanese parts of ESCI are not covered.
- **No large models.** Leading embedding models were not tested because they are too slow for 1.2 million products
  without a GPU.
