"""Chat API and page.

uv run uvicorn shopping_assistant.online.app:app
"""

import logging
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..agent.assistant import Assistant
from ..agent.tools import Toolbox
from ..llm import make_client
from ..search.service import Search
from .experiment import Experiment, Variant
from .store import Store

log = logging.getLogger("uvicorn.error")
PAGE = Path(__file__).with_name("chat.html")
EXPERIMENT = Experiment("reranker-1", (Variant("control", "hybrid"), Variant("treatment", "reranked")))
MAX_OPEN = 1000  # conversations kept in memory; the oldest idle one is dropped first


class Conversation:
    def __init__(self, visitor: str, assistant: Assistant):
        self.visitor, self.assistant = visitor, assistant
        self.lock = threading.Lock()
        self.turns = 0


class Message(BaseModel):
    visitor: str = Field(min_length=8, max_length=64)
    conversation: str | None = None
    text: str = Field(min_length=1, max_length=2000)


class Event(BaseModel):
    visitor: str = Field(min_length=8, max_length=64)
    conversation: str
    turn: int = Field(ge=0)
    kind: Literal["click", "up", "down"]
    product_id: str | None = Field(None, max_length=20)
    comment: str | None = Field(None, max_length=1000)


def create_app(store: Store | None = None, make_client=make_client) -> FastAPI:
    app = FastAPI(title="Shopping assistant")
    store = store or Store()
    client = None
    open_conversations: OrderedDict[str, Conversation] = OrderedDict()
    guard = threading.Lock()

    def find(conversation: str, visitor: str) -> Conversation:
        with guard:
            c = open_conversations.get(conversation)
            if c is None or c.visitor != visitor:
                raise HTTPException(404, "This conversation has ended. Please start a new one.")
            open_conversations.move_to_end(conversation)
            return c

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    # Plain `def` endpoints run in a thread pool, so a slow model call does not block other visitors.
    @app.post("/api/chat")
    def chat(m: Message):
        nonlocal client
        if m.conversation:
            cid, c = m.conversation, find(m.conversation, m.visitor)
        else:
            with guard:
                client = client or make_client()
            variant = EXPERIMENT.assign(m.visitor)
            cid = uuid.uuid4().hex
            c = Conversation(m.visitor, Assistant(Toolbox(Search(variant.search)), client, effort=variant.effort))
            store.start(cid, m.visitor, EXPERIMENT.name, variant.name)
            with guard:
                open_conversations[cid] = c
                while len(open_conversations) > MAX_OPEN:
                    open_conversations.popitem(last=False)
        if not c.lock.acquire(blocking=False):
            raise HTTPException(409, "Still answering the previous message.")
        try:
            turn = c.assistant.send(m.text)
            number = c.turns
            store.add_turn(cid, number, turn)
            c.turns += 1
        except openai.APIError as e:
            log.error("model call failed: %s (request %s)", type(e).__name__, getattr(e, "request_id", None))
            raise HTTPException(503, "The assistant is unavailable. Please try again in a moment.") from e
        finally:
            c.lock.release()
        seen = c.assistant.toolbox.seen
        return {
            "conversation": cid,
            "turn": number,
            "reply": turn.reply,
            "products": [{k: seen[p].get(k) for k in ("product_id", "title", "brand", "color")} for p in turn.products],
        }

    @app.post("/api/event", status_code=204)
    def event(e: Event):
        if e.turn >= find(e.conversation, e.visitor).turns:
            raise HTTPException(404, "There is no such turn.")
        store.add_event(e.conversation, e.turn, e.kind, e.product_id, e.comment)

    return app


def __getattr__(name):
    """Build the app only when uvicorn asks for it, so that importing this module opens no database."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
