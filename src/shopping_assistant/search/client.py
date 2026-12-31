"""Queries to Vespa."""

import time
from concurrent.futures import ThreadPoolExecutor

import httpx

URL = "http://localhost:8080/search/"
HITS = 100
# text() treats the query as plain words, so "-" or quotes in it are not operators.
KEYWORD = f"default contains ({{targetHits:{HITS}}}text(@q))"
# Looking at 1,000 more candidates finds 95% of the exact neighbours instead of 77%, for about 2 ms.
NEAREST = f"({{targetHits:{HITS}, hnsw.exploreAdditionalHits:1000}}nearestNeighbor(embedding, e))"
EXACT_NEAREST = f"({{targetHits:{HITS}, approximate:false}}nearestNeighbor(embedding, e))"
# rank profile -> how it finds products in the catalogue
SYSTEMS = {
    "bm25": KEYWORD,
    "semantic": NEAREST,
    "hybrid": f"{KEYWORD} or {NEAREST}",
    "hybrid_rrf": f"{KEYWORD} or {NEAREST}",
    "reranked": f"{KEYWORD} or {NEAREST}",
}
# rank() matches by the first argument only, so candidates with no matching word are kept.
# Without `syntax: none`, a "*" or "-" in the query is read as an operator and can make the search fail.
RERANK = 'rank(product_id in (@ids), default contains ({grammar.syntax:"none", grammar.composite:"or"}text(@q)))'


def inputs(system: str) -> dict[str, str]:
    """Query inputs of a rank profile. Vespa computes them from the query text."""
    out = {} if system == "bm25" else {"input.query(e)": "embed(arctic, @q)"}
    return out | ({"input.query(q_tokens)": "embed(tokenizer, @q)"} if system == "reranked" else {})


def _search(client: httpx.Client, where: str, query: str, system: str, **extra) -> list[dict]:
    body = {
        "yql": f"select product_id from product where {where}",
        "q": query,
        "language": "en",
        "hits": HITS,
        "timeout": "10s",
        "ranking.profile": system,
        "presentation.summary": "ids",
        **inputs(system),
        **extra,
    }
    r = client.post(URL, json=body)
    r.raise_for_status()
    root = r.json()["root"]
    # A timeout returns partial results with HTTP 200. That must not pass as a score.
    if root.get("errors") or not root.get("coverage", {}).get("full"):
        raise RuntimeError(f"incomplete result for {query!r}: {root.get('errors') or root.get('coverage')}")
    return root.get("children", [])


def run(
    queries: dict[str, str], system: str, candidates: dict[str, list[str]] | None = None, features=False, **extra
) -> dict:
    """query_id -> {product_id: score}, or {product_id: match features} with features=True.

    Searches the whole catalogue, or only orders the given candidates.
    """

    def one(item):
        qid, text = item
        if candidates is None:
            hits = _search(client, SYSTEMS[system], text, system, **extra)
        else:
            ids = candidates[qid]
            hits = _search(client, RERANK, text, system, ids=",".join(ids), hits=len(ids), **extra)
            if len(hits) != len(candidates[qid]):
                raise RuntimeError(f"query {qid}: {len(hits)} of {len(candidates[qid])} candidates came back")
        return qid, {
            h["fields"]["product_id"]: h["fields"]["matchfeatures"] if features else h["relevance"] for h in hits
        }

    with httpx.Client(timeout=30) as client, ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, queries.items()))


def latencies(queries: dict[str, str], system: str) -> list[float]:
    """Milliseconds per query, one at a time, after a short warm-up."""
    out = []
    with httpx.Client(timeout=30) as client:
        for i, text in enumerate(queries.values()):
            start = time.perf_counter()
            _search(client, SYSTEMS[system], text, system)
            if i >= 20:
                out.append((time.perf_counter() - start) * 1000)
    return out
