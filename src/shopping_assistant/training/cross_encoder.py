"""Fine-tune a small cross-encoder on ESCI train queries.

Each step takes a few queries with up to 16 labelled products each. The loss is a softmax over the
products of one query, with the ESCI gains as targets, so the model learns the order within a query.
Training runs on CPU and resumes from the last checkpoint.

    uv run --group train python -m shopping_assistant.training.cross_encoder
"""

import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..esci import catalogue, clean, judgements
from ..evaluation.metrics import RERANK, per_query
from ..paths import ROOT

BASE = ROOT / "data" / "base" / "ce-l6"  # cross-encoder/ms-marco-MiniLM-L6-v2
OUT = ROOT / "data" / "cross_encoder"
MAX_TOKENS = 64
LIST_SIZE = 16
QUERIES_PER_STEP = 4
LEARNING_RATE = 4e-5


def lists(split: str) -> list[tuple[str, str, list[str], list[str], list[int]]]:
    """(query_id, query, product_ids, titles, gains) per query, in a fixed order."""
    df = judgements(split).join(catalogue().select("product_id", "title"), on="product_id")
    grouped = df.group_by("query_id", "query").agg("product_id", "title", "gain").sort("query_id")
    return [
        (str(q), text, ids, [clean(t) for t in titles], gains) for q, text, ids, titles, gains in grouped.iter_rows()
    ]


def sample(gains: list[int], rng: random.Random) -> list[int]:
    """Up to LIST_SIZE products, always with at least one of the best ones."""
    idx = list(range(len(gains)))
    rng.shuffle(idx)
    best = max(idx, key=lambda i: gains[i])
    return [best, *[i for i in idx if i != best][: LIST_SIZE - 1]]


def evaluate(model, tok, data) -> float:
    model.eval()
    run, qrels = {}, {}
    with torch.inference_mode():
        for qid, query, ids, titles, gains in data:
            enc = tok(
                [query] * len(ids), titles, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
            )
            run[qid] = dict(zip(ids, model(**enc).logits[:, 0].tolist(), strict=True))
            qrels[qid] = dict(zip(ids, gains, strict=True))
    model.train()
    return float(per_query(RERANK, qrels, run)["ndcg"].mean())


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32).train()
    # Word embeddings are half of all weights. Freezing them makes a CPU step clearly faster.
    model.bert.embeddings.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=0.01)

    train = [x for x in lists("train") if len(set(x[4])) > 1]  # a list with one label teaches no order
    random.Random(0).shuffle(train)
    steps = len(train) // QUERIES_PER_STEP
    warmup = steps // 20
    rate = lambda s: min((s + 1) / warmup, (steps - s) / (steps - warmup))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    check = lists("tune")[:300]

    first, ckpt = 0, OUT / "checkpoint.pt"
    if ckpt.exists():
        state = torch.load(ckpt)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        first = state["step"]
    print(f"{len(train)} queries, {steps} steps, from {first}, tune nDCG {evaluate(model, tok, check):.4f}", flush=True)

    losses, start = [], time.time()
    for step in range(first, steps):
        rng = random.Random(step)
        batch = train[step * QUERIES_PER_STEP : (step + 1) * QUERIES_PER_STEP]
        a, b, targets = [], [], []
        for _, query, _, titles, gains in batch:
            idx = sample(gains, rng)
            a += [query] * len(idx)
            b += [titles[i] for i in idx]
            g = torch.tensor([gains[i] for i in idx], dtype=torch.float32)
            targets.append(g / g.sum())
        enc = tok(a, b, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        scores = model(**enc).logits[:, 0].split([len(t) for t in targets])
        loss = -sum((t * s.log_softmax(0)).sum() for s, t in zip(scores, targets, strict=True)) / len(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 100 == 0:
            left = (time.time() - start) / (step + 1 - first) * (steps - step - 1) / 60
            print(f"step {step + 1} loss {np.mean(losses[-100:]):.4f}, {left:.0f} min left", flush=True)
        if (step + 1) % 500 == 0:
            state = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": step + 1,
            }
            torch.save(state, ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").rename(ckpt)
            print(f"step {step + 1} tune nDCG {evaluate(model, tok, check):.4f}", flush=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print(f"done, tune nDCG {evaluate(model, tok, check):.4f}", flush=True)


if __name__ == "__main__":
    main()
