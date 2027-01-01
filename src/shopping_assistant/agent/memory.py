"""What the shop remembers about a shopper between visits. The shopper can see and delete all of it on the page."""

import re
from collections.abc import Iterable

MAX_FACTS = 30
MAX_LENGTH = 200
SECRET = re.compile(r"(?:\d[ -]?){12,}|\S+@\S+\.\S+|password|passcode|\bpin\b", re.IGNORECASE)


class FactError(Exception):
    """The message is shown to the model."""


class Memory:
    def __init__(self, facts: Iterable[dict] = ()):
        self._facts = {f["id"]: f["text"] for f in facts}

    def facts(self) -> list[dict]:
        return [{"id": i, "text": text} for i, text in self._facts.items()]

    def remember(self, text: str, replaces: int | None = None):
        text = " ".join(text.split())
        if not 0 < len(text) <= MAX_LENGTH:
            raise FactError(f"A fact must have 1 to {MAX_LENGTH} characters. Nothing was saved.")
        if SECRET.search(text):
            raise FactError("Card numbers, passwords and contact details are never saved.")
        if replaces is not None:
            if replaces not in self._facts:
                raise FactError(f"There is no saved fact {replaces}. Nothing was saved.")
            self._facts[replaces] = text
            return
        if text.lower() in (t.lower() for t in self._facts.values()):
            return
        if len(self._facts) >= MAX_FACTS:
            raise FactError("The memory is full. Nothing was saved.")
        self._facts[max(self._facts, default=0) + 1] = text

    def forget(self, fact: int):
        if self._facts.pop(fact, None) is None:
            raise FactError(f"There is no saved fact {fact}.")
