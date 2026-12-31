r"""Fine-tune the embedding model on ESCI train queries. An experiment: the result is not in use.

It ordered labelled products better but found no more exact matches in the full catalogue (docs/evaluation.md).

One encoder embeds queries and product titles. Each batch has one Exact product per query, plus one product
labelled Complement or Irrelevant for the same query as a hard negative. All other titles in the batch are
negatives too. Runs on CPU and resumes from the last checkpoint. Expects the original model in data/base/arctic-xs.

    PYTHONPATH=src uv run --no-project --with-requirements scripts/train-requirements.txt \
        python -m shopping_assistant.training.two_tower
"""

import random
import time

import numpy as np
import torch
from torch.nn.functional import cross_entropy, normalize
from transformers import AutoModel, AutoTokenizer

from ..paths import ROOT
from .cross_encoder import lists

BASE = ROOT / "data" / "base" / "arctic-xs"  # Snowflake/snowflake-arctic-embed-xs
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # as in vespa/services.xml
OUT = ROOT / "data" / "two_tower"
MAX_TOKENS = 64
BATCH = 64
EPOCHS = 4  # each epoch draws another Exact product and another hard negative per query
LEARNING_RATE = 3e-5
TEMPERATURE = 0.05


def encode(model, tok, texts: list[str]) -> torch.Tensor:
    enc = tok(texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
    return normalize(model(**enc).last_hidden_state[:, 0], dim=-1)


def recall_at_10(model, tok, data) -> float:
    """Share of a query's Exact titles in its top 10, among all titles labelled for the sampled queries."""
    model.eval()
    titles = sorted({t for *_, ts, _ in data for t in ts})
    place = {t: i for i, t in enumerate(titles)}
    with torch.inference_mode():
        docs = torch.cat([encode(model, tok, titles[i : i + 128]) for i in range(0, len(titles), 128)])
        queries = encode(model, tok, [QUERY_PREFIX + q for _, q, *_ in data])
    top = (queries @ docs.T).topk(10).indices.tolist()
    model.train()
    out = []
    for (*_, ts, gains), found in zip(data, top, strict=True):
        exact = {place[t] for t, g in zip(ts, gains, strict=True) if g == 100}
        if exact:
            out.append(len(exact & set(found)) / min(10, len(exact)))
    return float(np.mean(out))


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModel.from_pretrained(BASE, dtype=torch.float32, add_pooling_layer=False).train()
    model.embeddings.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=0.01)

    train = [x for x in lists("train") if 100 in x[4]]
    per_epoch = len(train) // BATCH
    steps = per_epoch * EPOCHS
    warmup = steps // 20
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0, steps - s) / (steps - warmup))
    )
    check = lists("tune")[:300]

    first, ckpt = 0, OUT / "checkpoint.pt"
    if ckpt.exists():
        state = torch.load(ckpt)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        first = state["step"]
    print(
        f"{len(train)} queries, {steps} steps, from {first}, recall {recall_at_10(model, tok, check):.4f}", flush=True
    )

    losses, start = [], time.time()
    for step in range(first, steps):
        epoch, number = divmod(step, per_epoch)
        order = list(range(len(train)))
        random.Random(epoch).shuffle(order)
        rng = random.Random(step)
        queries, exact, hard = [], [], []
        for i in order[number * BATCH : (number + 1) * BATCH]:
            _, query, _, titles, gains = train[i]
            queries.append(QUERY_PREFIX + query)
            exact.append(rng.choice([t for t, g in zip(titles, gains, strict=True) if g == 100]))
            bad = [t for t, g in zip(titles, gains, strict=True) if g <= 1]
            if bad:
                hard.append(rng.choice(bad))
        scores = encode(model, tok, queries) @ encode(model, tok, exact + hard).T / TEMPERATURE
        loss = cross_entropy(scores, torch.arange(len(queries)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        losses.append(loss.item())
        if (step + 1) % 50 == 0:
            left = (time.time() - start) / (step + 1 - first) * (steps - step - 1) / 60
            print(f"step {step + 1} loss {np.mean(losses[-50:]):.4f}, {left:.0f} min left", flush=True)
        if (step + 1) % 200 == 0:
            state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}
            torch.save(state | {"step": step + 1}, ckpt.with_suffix(".tmp"))
            ckpt.with_suffix(".tmp").rename(ckpt)
            print(f"step {step + 1} recall {recall_at_10(model, tok, check):.4f}", flush=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    print(f"done, recall {recall_at_10(model, tok, check):.4f}", flush=True)


if __name__ == "__main__":
    main()
