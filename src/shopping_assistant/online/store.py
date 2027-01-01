"""SQLite: every turn with its tool calls, clicks and ratings, and the cart, memory and demo orders of each visitor."""

import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from ..agent.assistant import Turn
from ..paths import ROOT

CARD_NUMBER = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
SCHEMA = """
create table if not exists conversations (
    id text primary key, visitor text not null, experiment text not null, variant text not null, started real not null
);
create table if not exists turns (
    conversation text not null references conversations(id), number integer not null, at real not null,
    trace text not null, primary key (conversation, number)
);
create table if not exists events (
    conversation text not null references conversations(id), number integer not null, at real not null,
    kind text not null check (kind in ('click', 'up', 'down')), product_id text, comment text
);
create table if not exists carts (visitor text primary key, lines text not null);
create table if not exists memories (visitor text primary key, facts text not null);
create table if not exists orders (
    id text primary key, visitor text not null, conversation text, at real not null, lines text not null
);
create index if not exists events_by_conversation on events (conversation, number);
"""


class Store:
    def __init__(self, path: Path | str = ROOT / "data" / "conversations.db"):
        self.path = str(path)
        with self._db() as db:
            db.execute("pragma journal_mode = wal")
            db.executescript(SCHEMA)

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10, autocommit=True)
        db.row_factory = sqlite3.Row
        db.execute("pragma foreign_keys = on")
        return closing(db)

    def start(self, conversation: str, visitor: str, experiment: str, variant: str):
        with self._db() as db:
            row = (conversation, visitor, experiment, variant, time.time())
            db.execute("insert into conversations values (?, ?, ?, ?, ?)", row)

    def add_turn(self, conversation: str, number: int, turn: Turn):
        trace = asdict(turn)
        trace |= {k: CARD_NUMBER.sub("[card number removed]", trace[k]) for k in ("user", "reply")}
        with self._db() as db:
            row = (conversation, number, time.time(), json.dumps(trace, ensure_ascii=False))
            db.execute("insert into turns values (?, ?, ?, ?)", row)

    def add_event(self, conversation: str, number: int, kind: str, product_id=None, comment=None):
        with self._db() as db:
            row = (conversation, number, time.time(), kind, product_id, comment)
            db.execute("insert into events values (?, ?, ?, ?, ?, ?)", row)

    def cart(self, visitor: str) -> list[dict]:
        with self._db() as db:
            row = db.execute("select lines from carts where visitor = ?", (visitor,)).fetchone()
        return json.loads(row["lines"]) if row else []

    def save_cart(self, visitor: str, lines: list[dict]):
        with self._db() as db:
            db.execute("replace into carts values (?, ?)", (visitor, json.dumps(lines, ensure_ascii=False)))

    def memory(self, visitor: str) -> list[dict]:
        with self._db() as db:
            row = db.execute("select facts from memories where visitor = ?", (visitor,)).fetchone()
        return json.loads(row["facts"]) if row else []

    def save_memory(self, visitor: str, facts: list[dict]):
        with self._db() as db:
            db.execute("replace into memories values (?, ?)", (visitor, json.dumps(facts, ensure_ascii=False)))

    def order(self, visitor: str, conversation: str | None, lines: list[dict]) -> str:
        """Turn the cart into a demo order. Both happen or neither does."""
        order = uuid.uuid4().hex[:8]
        with self._db() as db:
            db.execute("begin immediate")
            row = (order, visitor, conversation, time.time(), json.dumps(lines, ensure_ascii=False))
            db.execute("insert into orders values (?, ?, ?, ?, ?)", row)
            db.execute("delete from carts where visitor = ?", (visitor,))
            db.execute("commit")
        return order

    def outcomes(self, experiment: str) -> dict[str, list[dict]]:
        """One row of outcome metrics per visitor, grouped by variant."""
        with self._db() as db:
            rows = db.execute(
                """
                select c.variant,
                    exists(select 1 from events e join conversations x on x.id = e.conversation
                        where x.visitor = c.visitor and x.experiment = c.experiment and e.kind = 'click') as clicked,
                    exists(select 1 from events e join conversations x on x.id = e.conversation
                        where x.visitor = c.visitor and x.experiment = c.experiment and e.kind = 'down') as thumbs_down,
                    avg(json_extract(t.trace, '$.status') <> 'ok') as failed_turns,
                    avg(json_extract(t.trace, '$.seconds')) as seconds
                from conversations c join turns t on t.conversation = c.id
                where c.experiment = ? group by c.variant, c.visitor
                """,
                (experiment,),
            ).fetchall()
        groups: dict[str, list[dict]] = {}
        for r in rows:
            groups.setdefault(r["variant"], []).append({k: float(r[k]) for k in r.keys() if k != "variant"})
        return groups

    def suspicious(self) -> list[dict]:
        """Turns worth reading: rated down, failed, with a failed tool call, or naming a product no tool returned."""
        with self._db() as db:
            rows = db.execute(
                """
                select t.conversation, t.number, t.trace, c.variant,
                    (select group_concat(coalesce(e.comment, ''), ' | ') from events e
                        where e.conversation = t.conversation and e.number = t.number and e.kind = 'down') as down
                from turns t join conversations c on c.id = t.conversation
                where down is not null or json_extract(t.trace, '$.status') <> 'ok'
                    or json_array_length(t.trace, '$.unknown_products') > 0
                    or exists (select 1 from json_each(t.trace, '$.steps') where json_extract(value, '$.error'))
                order by t.at
                """
            ).fetchall()
            before = "select trace from turns where conversation = ? and number <= ? order by number"
            out = []
            for r in rows:
                trace = json.loads(r["trace"])
                reasons = [
                    *(["rated down"] if r["down"] is not None else []),
                    *([trace["status"]] if trace["status"] != "ok" else []),
                    *(["unknown product"] if trace["unknown_products"] else []),
                    *(["tool error"] if any(s["error"] for s in trace["steps"]) else []),
                ]
                messages = [
                    json.loads(x["trace"])["user"] for x in db.execute(before, (r["conversation"], r["number"]))
                ]
                out.append(
                    {
                        "id": f"{r['conversation']}-{r['number']}",
                        "variant": r["variant"],
                        "reasons": reasons,
                        "comment": r["down"] or None,
                        "messages": messages,
                        "reply": trace["reply"],
                    }
                )
        return out
