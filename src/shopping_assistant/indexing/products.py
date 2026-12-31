"""Write the catalogue to stdout as Vespa feed operations (JSON lines).

python -m shopping_assistant.indexing.products | vespa feed -
"""

import json
import sys

from ..esci import FIELDS, catalogue, clean


def main():
    for pid, *values in catalogue().iter_rows():
        fields = {k: c for k, v in zip(FIELDS, values, strict=True) if (c := clean(v))}
        doc = {"put": f"id:shop:product::{pid}", "fields": {"product_id": pid, **fields}}
        sys.stdout.write(json.dumps(doc, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
