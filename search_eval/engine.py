"""Queries to Vespa."""

from concurrent.futures import ThreadPoolExecutor

import httpx

from .data import FIELDS

URL = "http://localhost:8080/search/"
HITS = 100
# text() treats the query as plain words, so "-" or quotes in it are not operators.
TERMS = "default contains ({{{hint}}}text(@q))"
RETRIEVE = "select product_id from product where " + TERMS.format(hint=f"targetHits:{HITS}")
# rank() matches by the first argument only, so candidates with no matching word are kept.
RERANK = "select product_id from product where rank(product_id in (@ids), " + TERMS.format(hint='grammar:"any"') + ")"


def _search(client: httpx.Client, yql: str, query: str, weights: dict, profile: str, **extra) -> list[dict]:
    body = {
        "yql": yql, "q": query, "language": "en", "hits": HITS, "timeout": "10s",
        "ranking.profile": profile, "presentation.summary": "ids",
        **{f"input.query(w_{k})": v for k, v in weights.items()}, **extra,
    }
    r = client.post(URL, json=body)
    r.raise_for_status()
    root = r.json()["root"]
    # A timeout returns partial results with HTTP 200. That must not pass as a score.
    if root.get("errors") or not root.get("coverage", {}).get("full"):
        raise RuntimeError(f"incomplete result for {query!r}: {root.get('errors') or root.get('coverage')}")
    return root.get("children", [])


def run(queries: dict[str, str], weights: dict, candidates: dict[str, list[str]] | None = None, features=False) -> dict:
    """query_id -> {product_id: score}; with features=True, the score is the per-field BM25 list."""
    profile = "bm25_features" if features else "bm25"

    def one(item):
        qid, text = item
        if candidates is None:
            hits = _search(client, RETRIEVE, text, weights, profile)
        else:
            hits = _search(client, RERANK, text, weights, profile, ids=",".join(candidates[qid]))
            if len(hits) != len(candidates[qid]):
                raise RuntimeError(f"query {qid}: {len(hits)} of {len(candidates[qid])} candidates came back")
        if features:
            return qid, {h["fields"]["product_id"]: [h["fields"]["matchfeatures"][f"bm25({f})"] for f in FIELDS] for h in hits}
        return qid, {h["fields"]["product_id"]: h["relevance"] for h in hits}

    with httpx.Client(timeout=30) as client, ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, queries.items()))
