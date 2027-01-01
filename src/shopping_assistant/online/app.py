"""Chat API and page.

uv run uvicorn shopping_assistant.online.app:app
"""

import logging
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import openai
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..agent.assistant import Assistant
from ..agent.cart import CART_CHANGED, Cart, CartError
from ..agent.memory import FactError, Memory
from ..agent.tools import Toolbox
from ..llm import make_client
from ..search.service import Search
from .experiment import Experiment, Variant
from .store import Store

log = logging.getLogger("uvicorn.error")
PAGE = Path(__file__).with_name("chat.html")
EXPERIMENT = Experiment("reranker-1", (Variant("control", "hybrid"), Variant("treatment", "reranked")))
ORDERED = "The shopper pressed the order button. The demo order was placed and the cart is now empty."
MAX_OPEN = 1000  # conversations kept in memory; the oldest idle one is dropped first


class Conversation:
    def __init__(self, visitor: str, assistant: Assistant):
        self.visitor, self.assistant = visitor, assistant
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


class Visitor(BaseModel):
    visitor: str = Field(min_length=8, max_length=64)
    conversation: str | None = None


class CartChange(Visitor):
    product_id: str = Field(max_length=20)
    quantity: int


class ForgetFact(Visitor):
    fact_id: int


class Order(Visitor):
    expected: dict[str, int]  # what the shopper saw when they pressed the button: product id -> quantity


def create_app(store: Store | None = None, make_client=make_client) -> FastAPI:
    app = FastAPI(title="Shopping assistant")
    store = store or Store()
    client = None
    open_conversations: OrderedDict[str, Conversation] = OrderedDict()
    guard = threading.Lock()
    busy: set[str] = set()  # visitors whose cart is in use

    @contextmanager
    def only_one(visitor: str):
        """One request at a time per visitor, so that two of them cannot overwrite each other's cart."""
        with guard:
            if visitor in busy:
                raise HTTPException(409, "Still answering the previous message.")
            busy.add(visitor)
        try:
            yield
        finally:
            with guard:
                busy.discard(visitor)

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
        with only_one(m.visitor):
            saved = store.cart(m.visitor)
            if saved != c.assistant.toolbox.cart.lines():
                c.assistant.toolbox.cart = Cart(saved)
                c.assistant.note(CART_CHANGED)
            facts = store.memory(m.visitor)
            if facts != c.assistant.toolbox.memory.facts():
                c.assistant.toolbox.memory = Memory(facts)
                c.assistant.note_memory()
            try:
                turn = c.assistant.send(m.text)
            except openai.APIError as e:
                log.error("model call failed: %s (request %s)", type(e).__name__, getattr(e, "request_id", None))
                raise HTTPException(503, "The assistant is unavailable. Please try again in a moment.") from e
            number = c.turns
            store.add_turn(cid, number, turn)
            store.save_cart(m.visitor, turn.cart)
            store.save_memory(m.visitor, turn.memory)
            c.turns += 1
        seen = c.assistant.toolbox.seen
        return {
            "conversation": cid,
            "turn": number,
            "reply": turn.reply,
            "products": [{k: seen[p].get(k) for k in ("product_id", "title", "brand", "color")} for p in turn.products],
            "cart": turn.cart,
            "checkout": turn.checkout,
            "memory": turn.memory,
        }

    @app.post("/api/cart")
    def cart(r: Visitor):
        return store.cart(r.visitor)

    @app.post("/api/cart/set")
    def change_cart(r: CartChange):
        known = {}
        if r.conversation:
            known = find(r.conversation, r.visitor).assistant.toolbox.seen
        with only_one(r.visitor):
            cart = Cart(store.cart(r.visitor))
            product = {line["product_id"]: line for line in cart.lines()}.get(r.product_id) or known.get(r.product_id)
            if product is None:
                raise HTTPException(404, "This product is not available any more. Please search for it again.")
            try:
                cart.set(product, r.quantity)
            except CartError as e:
                raise HTTPException(422, str(e)) from e
            store.save_cart(r.visitor, cart.lines())
            return cart.lines()

    @app.post("/api/memory")
    def memory(r: Visitor):
        return store.memory(r.visitor)

    @app.post("/api/memory/forget")
    def forget(r: ForgetFact):
        with only_one(r.visitor):
            memory = Memory(store.memory(r.visitor))
            try:
                memory.forget(r.fact_id)
            except FactError as e:
                raise HTTPException(404, str(e)) from e
            store.save_memory(r.visitor, memory.facts())
            return memory.facts()

    @app.post("/api/order")
    def order(r: Order):
        """The only way to order. The assistant has no tool for it."""
        c = find(r.conversation, r.visitor) if r.conversation else None
        with only_one(r.visitor):
            lines = store.cart(r.visitor)
            if not lines or {line["product_id"]: line["quantity"] for line in lines} != r.expected:
                raise HTTPException(409, "Your cart has changed. Please check it again.")
            number = store.order(r.visitor, r.conversation, lines)
            if c:
                c.assistant.toolbox.cart = Cart()
                c.assistant.note(ORDERED)
        return {"order": number}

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
