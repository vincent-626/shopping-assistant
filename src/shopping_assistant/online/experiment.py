"""A/B tests: which visitor gets which version, and how the versions compare.

uv run python -m shopping_assistant.online.experiment
"""

import argparse
import hashlib
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Variant:
    """One version of the assistant."""

    name: str
    search: str = "hybrid"
    effort: str = "medium"


@dataclass(frozen=True)
class Experiment:
    """Visitors are split evenly between the variants. The first one is the control."""

    name: str
    variants: tuple[Variant, ...]

    def assign(self, visitor: str) -> Variant:
        """The same visitor always gets the same variant. A new experiment name reshuffles everyone."""
        digest = hashlib.sha256(f"{self.name}:{visitor}".encode()).digest()
        return self.variants[int.from_bytes(digest[:8]) % len(self.variants)]


def uneven_split_p(counts: list[int]) -> float:
    """p-value of a chi-squared test that two groups were split 50/50.

    A very small value (below 0.001) means assignment or logging is broken, so do not trust the results.
    """
    a, b = counts
    return math.erfc(math.sqrt((a - b) ** 2 / (a + b) / 2)) if a + b else 1.0


def compare(control: list[float], treatment: list[float], rounds: int = 10_000) -> dict:
    """Difference of means with a 95% bootstrap interval. One value per visitor, because one visitor's
    conversations are not independent of each other."""
    rng = np.random.default_rng(0)
    c, t = np.asarray(control, float), np.asarray(treatment, float)
    means = [np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(rounds)]) for x in (c, t)]
    low, high = np.percentile(means[1] - means[0], [2.5, 97.5])
    return {"control": c.mean(), "treatment": t.mean(), "difference": t.mean() - c.mean(), "ci95": [low, high]}


def visitors_needed(rate: float, lift: float) -> int:
    """Visitors per variant to detect `rate` -> `rate + lift` with 80% power at the 5% level."""
    p2 = rate + lift
    return math.ceil((1.96 + 0.8416) ** 2 * (rate * (1 - rate) + p2 * (1 - p2)) / lift**2)


def main():
    from .store import Store

    parser = argparse.ArgumentParser(description="Compare the two variants of an experiment")
    parser.add_argument("--experiment", help="default: the one the app runs now")
    name = parser.parse_args().experiment
    if name is None:
        from .app import EXPERIMENT

        name = EXPERIMENT.name
    groups = Store().outcomes(name)
    if len(groups) != 2 or min(len(g) for g in groups.values()) < 2:
        print(f"{name}: not enough visitors yet ({ {k: len(v) for k, v in groups.items()} })")
        return
    (a, control), (b, treatment) = sorted(groups.items(), key=lambda kv: kv[0] != "control")
    p = uneven_split_p([len(control), len(treatment)])
    print(f"{name}: {a} {len(control)} visitors, {b} {len(treatment)} visitors, split check p = {p:.3f}")
    if p < 0.001:
        print("The split is uneven. Find out why before reading the results.")
    for metric in ("clicked", "thumbs_down", "failed_turns", "seconds"):
        r = compare([v[metric] for v in control], [v[metric] for v in treatment])
        low, high = r["ci95"]
        print(f"{metric:>13}: {r['control']:.3f} -> {r['treatment']:.3f}, difference [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
