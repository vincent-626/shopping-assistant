"""Turn real failures into test cases.

Prints logged turns that look wrong, one JSON object per line. Read them, decide what the assistant should
have done, remove personal details, and add the useful ones to evaluation/conversation/scripted.json.

    uv run python -m shopping_assistant.online.review
"""

import json

from .store import Store

if __name__ == "__main__":
    for turn in Store().suspicious():
        print(json.dumps(turn, ensure_ascii=False))
