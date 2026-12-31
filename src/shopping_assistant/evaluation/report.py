"""Turn the results files into the chart and tables used in the docs.

python -m shopping_assistant.evaluation.report
"""

import json
import re

from ..paths import IMAGES, RESULTS, ROOT

NAMES = {
    "bm25": "Keyword (BM25)",
    "semantic": "Semantic (embeddings)",
    "hybrid": "Hybrid, weighted sum",
    "hybrid_rrf": "Hybrid, rank fusion",
    "reranked": "Hybrid + reranker",
}
COLUMNS = {
    "catalogue recall@100": "Recall@100",
    "catalogue ndcg@10": "nDCG@10",
    "catalogue judged@10": "Judged@10",
    "rerank ndcg": "nDCG, labelled products",
}
PANELS = [
    ("catalogue recall@100", "Recall@100", "Share of known exact matches found", (0.44, 0.58), 0.04),
    ("catalogue ndcg@10", "nDCG@10", "Quality of the first ten results", (0.23, 0.33), 0.03),
]
DOCS = [ROOT / "README.md", ROOT / "docs" / "evaluation.md"]


def results_table(report: dict) -> str:
    rows = [
        "| System | " + " | ".join(COLUMNS.values()) + " | Latency p50 / p95 |",
        "|---|" + "---:|" * (len(COLUMNS) + 1),
    ]
    for system, r in report["systems"].items():
        cells = [f"{r['scores'][c]['mean']:.3f}" for c in COLUMNS]
        ms = r["latency_ms"]
        rows.append(f"| {NAMES[system]} | {' | '.join(cells)} | {ms['p50']:.0f} / {ms['p95']:.0f} ms |")
    return "\n".join(rows)


def differences_table(report: dict) -> str:
    rows = ["| Compared with keyword search | " + " | ".join(COLUMNS.values()) + " |", "|---|" + "---:|" * len(COLUMNS)]
    for system, r in report["systems"].items():
        if system == "bm25":
            continue
        cells = []
        for c in COLUMNS:
            d = r["minus_bm25"][c]
            cells.append(f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
        rows.append(f"| {NAMES[system]} | {' | '.join(cells)} |")
    return "\n".join(rows)


def chart(report: dict) -> str:
    """Two panels of means with 95% intervals. The dashed line marks the keyword baseline."""
    left, width, gap, top, row = 180, 285, 40, 84, 38
    bottom = top + row * len(NAMES)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {bottom + 48}" role="img" aria-labelledby="t">',
        '<title id="t">Recall@100 and nDCG@10 for each search system, with 95% intervals</title>',
        '<style>text{font-family:Inter,"Segoe UI",Helvetica,Arial,sans-serif;font-size:13px;fill:#191919}'
        ".h{font-size:16px;font-weight:600}.m{fill:#666}.e{text-anchor:end}.c{text-anchor:middle}"
        ".v{text-anchor:middle;paint-order:stroke;stroke:#fff;stroke-width:4px}</style>",
        f'<rect width="820" height="{bottom + 48}" fill="#fff"/>',
    ]
    for i, name in enumerate(NAMES.values()):
        out.append(f'<text class="e" x="{left - 14}" y="{top + row * (i + 0.5) + 4:.1f}">{name}</text>')
    for p, (key, title, subtitle, (low, high), step) in enumerate(PANELS):
        x0 = left + p * (width + gap)

        def x(v, x0=x0, low=low, high=high):
            return x0 + (v - low) / (high - low) * width

        out.append(f'<text class="h" x="{x0}" y="28">{title}</text><text class="m" x="{x0}" y="48">{subtitle}</text>')
        tick = low
        while tick <= high + 1e-9:
            out.append(f'<path d="M{x(tick):.1f} {top}V{bottom}" stroke="#e4e4e4"/>')
            out.append(f'<text class="m c" x="{x(tick):.1f}" y="{bottom + 20}">{tick:.2f}</text>')
            tick += step
        base = x(report["systems"]["bm25"]["scores"][key]["mean"])
        out.append(
            f'<path d="M{base:.1f} {top + row / 2}V{bottom}" stroke="#666" stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        for i, system in enumerate(NAMES):
            s, y = report["systems"][system]["scores"][key], top + row * (i + 0.5)
            a, b = s["ci95"]
            out.append(
                f'<path d="M{x(a):.1f} {y}H{x(b):.1f}" stroke="#257de0" stroke-width="2" stroke-linecap="round"/>'
            )
            out.append(
                f'<circle cx="{x(s["mean"]):.1f}" cy="{y}" r="6" fill="#257de0" stroke="#fff" stroke-width="2"/>'
            )
            out.append(f'<text class="v" x="{x(s["mean"]):.1f}" y="{y - 10}">{s["mean"]:.3f}</text>')
    return "\n".join([*out, "</svg>", ""])


def load() -> tuple[dict, dict]:
    """The development and the official test results."""
    return tuple(json.loads((RESULTS / f"retrieval_{split}.json").read_text()) for split in ("dev", "test"))


def fill(text: str, dev: dict, test: dict) -> str:
    """Replace the generated blocks, marked with HTML comments, in a Markdown file."""
    tables = {"results": results_table(dev), "differences": differences_table(dev), "test": results_table(test)}
    for name, table in tables.items():
        block = f"<!-- {name}:start -->\n{table}\n<!-- {name}:end -->"
        text = re.sub(rf"<!-- {name}:start -->.*?<!-- {name}:end -->", lambda _, b=block: b, text, flags=re.S)
    return text


def main():
    dev, test = load()
    (IMAGES / "retrieval.svg").write_text(chart(test))
    for doc in DOCS:
        doc.write_text(fill(doc.read_text(), dev, test))


if __name__ == "__main__":
    main()
