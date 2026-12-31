"""Check that every product is indexed and has an embedding."""

import sys

import httpx

from ..esci import catalogue
from ..search.client import URL


def count(where: str, **extra) -> int:
    body = {"yql": f"select * from product where {where}", "hits": 0, "timeout": "20s", **extra}
    return httpx.post(URL, json=body, timeout=30).raise_for_status().json()["root"]["fields"]["totalCount"]


def main():
    want, products = len(catalogue()), count("true")
    # Exact search over everything only matches products that have a vector.
    vectors = count(
        f"{{targetHits:{want}, approximate:false}}nearestNeighbor(embedding, e)",
        **{"ranking.profile": "semantic", "q": "shoes", "input.query(e)": "embed(arctic, @q)"},
    )
    print(f"{products:,} of {want:,} products indexed, {vectors:,} with an embedding")
    if not products == vectors == want:
        sys.exit("The index is incomplete. Run the feed again.")


if __name__ == "__main__":
    main()
