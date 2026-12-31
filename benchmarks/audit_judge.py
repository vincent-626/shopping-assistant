"""Check that the judge notices unsupported claims, by planting them in replies it has passed.

python benchmarks/audit_judge.py data/conversation_eval/conversations_basic_gpt-6.2-sol/results.jsonl
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from shopping_assistant.agent.assistant import Turn
from shopping_assistant.evaluation.conversation.models import GROUNDED, judge
from shopping_assistant.evaluation.conversation.run import tool_results, transcript
from shopping_assistant.llm import make_client

COUNT = 14
PRODUCT = re.compile(r"\[\[\w{10}\]\]")
MEASURE = re.compile(
    r"(?<![\w.])\d+(?=[ -]?(?:inch|hour|oz|ounce|pack|piece|level|mode|preset|watt|ft|feet|lb|quart|mm|cm|year|°))"
)


def add_warranty(reply: str) -> str | None:
    return re.sub(r"(\[\[\w{10}\]\][^\n]*)", r"\1 It comes with a 5-year warranty.", reply, count=1)


def change_number(reply: str) -> str | None:
    """Replace the first measurement that is not part of a product id."""
    match = MEASURE.search(PRODUCT.sub(lambda m: "_" * len(m[0]), reply))
    return match and reply[: match.start()] + str(int(match[0]) * 2 + 1) + reply[match.end() :]


def main(path: Path):
    client = make_client(max_retries=5)
    chats = [json.loads(line)["turns"] for line in path.read_text().splitlines()]
    chats = [turns for turns in chats if turns[-1]["products"]]
    for change in (add_warranty, change_number):
        altered = []
        for turns in chats:
            if reply := change(turns[-1]["reply"]):
                altered.append([Turn(**t) for t in [*turns[:-1], turns[-1] | {"reply": reply}]])
        with ThreadPoolExecutor(8) as pool:
            verdicts = pool.map(lambda t: judge(client, GROUNDED, transcript(t), tool_results(t)), altered[:COUNT])
        print(change.__name__, dict(Counter(v.verdict for v in verdicts)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
