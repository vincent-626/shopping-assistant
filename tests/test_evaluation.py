import json
import math

import numpy as np
import pytest

from shopping_assistant.esci import clean, judgements, split_of
from shopping_assistant.evaluation.metrics import RERANK, RETRIEVE, ci95, condensed, per_query
from shopping_assistant.evaluation.report import DOCS, chart, fill
from shopping_assistant.indexing.embeddings import bfloat16_hex
from shopping_assistant.paths import IMAGES, RAW, RESULTS


def test_ndcg_matches_hand_calculation_with_paper_gains():
    qrels = {"q": {"e": 100, "s": 10, "i": 0}}
    run = {"q": {"s": 3.0, "e": 2.0, "i": 1.0}}
    want = (0.1 + 1 / math.log2(3)) / (1 + 0.1 / math.log2(3))
    assert np.isclose(per_query(RERANK, qrels, run)["ndcg"][0], want, atol=1e-4)


def test_recall_counts_only_exact_products():
    qrels = {"q": {"e1": 100, "e2": 100, "s": 10}}
    assert per_query(RETRIEVE, qrels, {"q": {"e1": 2.0, "s": 1.0}})["recall@100"][0] == 0.5


def test_query_without_results_scores_zero_not_skipped():
    qrels = {"a": {"x": 100}, "b": {"y": 100}}
    assert per_query(RERANK, qrels, {"a": {"x": 1.0}})["ndcg"].tolist() == [1.0, 0.0]


def test_empty_result_list_scores_zero():
    qrels = {"a": {"x": 100}, "b": {"y": 100}}
    assert per_query(RETRIEVE, qrels, {"a": {"x": 1.0}, "b": {}})["recall@100"].tolist() == [1.0, 0.0]


def test_condensed_drops_unjudged():
    assert condensed({"q": {"a": 100}}, {"q": {"a": 1.0, "z": 2.0}}) == {"q": {"a": 1.0}}


def test_ci_contains_mean():
    v = np.random.default_rng(1).normal(0.5, 0.1, 500)
    low, high = ci95(v)
    assert low < v.mean() < high


def test_clean_strips_markup_but_keeps_text():
    assert clean("<p>5 &lt; 6 &amp; blue<br>shoe</p>") == "5 < 6 & blue shoe"
    assert clean(None) == ""


def test_official_test_queries_never_leave_test():
    assert all(split_of(q, "test") == "test" for q in range(1000))


@pytest.mark.skipif(not (RAW / "examples.parquet").exists(), reason="needs the ESCI data")
def test_splits_share_no_queries():
    ids = {s: set(judgements(s)["query_id"]) for s in ("train", "tune", "dev", "test")}
    assert len(set().union(*ids.values())) == sum(map(len, ids.values())) == 29844
    assert len(ids["test"]) == 8956


def test_bfloat16_hex_round_trips_within_precision():
    v = np.array([1.0, -0.5, 0.123456, -3.1e-3], np.float32)
    words = np.frombuffer(bytes.fromhex(bfloat16_hex(v)), ">u2").astype(np.uint32) << 16
    assert bfloat16_hex(v).startswith("3f80bf00")
    assert np.allclose(words.astype(np.uint32).view(np.float32), v, rtol=1 / 256)


def test_docs_match_the_results_file():
    report = json.loads((RESULTS / "retrieval_dev.json").read_text())
    assert (IMAGES / "retrieval.svg").read_text() == chart(report)
    for doc in DOCS:
        assert doc.read_text() == fill(doc.read_text(), report)
