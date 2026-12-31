"""List candidate shoppers for the hard set.

    uv run python -m shopping_assistant.evaluation.conversation.hard_queries

- hard to find: the first 8 results contain no Exact product although the catalogue has some, so an assistant that only
  passes the shopper's words to the search fails
- many details: at least 6 words
- ordinary: 3 to 5 words, for shoppers who are difficult in the way they write

The ids used are in hard_shoppers.json. Needs Vespa, but no language model.
"""

import re
from concurrent.futures import ThreadPoolExecutor

from ...search.service import Search, has_words
from .cases import shoppers

# No listing can confirm these, or they are not suitable for a public test.
LEFT_OUT = re.compile(
    r"\$|\b(best|rated|deals?|sales?|cheap\w*|price\w*|under|prime|used|cialis|sex\w*|adult|erection|vibrat\w*|"
    r"reviews?|free shipping|amazon)\b",
    re.IGNORECASE,
)


def main():
    search = Search("reranked")
    cases = [c for c in shoppers("tune", 3) if has_words(c.need) and not LEFT_OUT.search(c.need)]
    with ThreadPoolExecutor(6) as pool:
        results = pool.map(lambda c: search.search(c.need), cases)
    pools: dict[str, list] = {"hard to find": [], "many details": [], "ordinary": []}
    for case, products in zip(cases, results, strict=True):
        if not any(case.labels.get(p["product_id"]) == 100 for p in products):
            pools["hard to find"].append(case)
        else:
            pools["many details" if len(case.need.split()) >= 6 else "ordinary"].append(case)
    for name, found in pools.items():
        print(f"\n{name}: {len(found)} of {len(cases)}")
        for i in range(48):  # evenly spread
            case = found[int(i * len(found) / 48)]
            print(f"  {case.id}  {case.need}")


if __name__ == "__main__":
    main()
