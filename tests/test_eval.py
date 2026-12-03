import math
import numpy as np
import pytest
from pathlib import Path

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import (
    compute_single_query_metrics,
    evaluate_run,
    paired_bootstrap_test,
    read_trec_run,
    write_trec_run,
)

def test_single_query_metrics_rank_1():
    retrieved = ["doc_A", "doc_B", "doc_C"]
    m = compute_single_query_metrics(retrieved, "doc_A", max_k=1000)
    assert m["gold_rank"] == 1.0
    assert math.isclose(m["ndcg@1000"], 1.0 / math.log2(2), rel_tol=1e-6)
    assert math.isclose(m["mrr@1000"], 1.0, rel_tol=1e-6)
    assert m["recall@1000"] == 1.0
    assert m["recall@100"] == 1.0
    assert m["success@10"] == 1.0

def test_single_query_metrics_rank_3():
    retrieved = ["doc_A", "doc_B", "doc_C"]
    m = compute_single_query_metrics(retrieved, "doc_C", max_k=1000)
    assert m["gold_rank"] == 3.0
    assert math.isclose(m["ndcg@1000"], 1.0 / math.log2(4), rel_tol=1e-6)  # 0.5
    assert math.isclose(m["mrr@1000"], 1.0 / 3.0, rel_tol=1e-6)
    assert m["recall@1000"] == 1.0
    assert m["recall@100"] == 1.0
    assert m["success@10"] == 1.0

def test_single_query_metrics_rank_50():
    retrieved = [f"doc_{i}" for i in range(1, 101)]
    m = compute_single_query_metrics(retrieved, "doc_50", max_k=1000)
    assert m["gold_rank"] == 50.0
    assert math.isclose(m["ndcg@1000"], 1.0 / math.log2(51), rel_tol=1e-6)
    assert math.isclose(m["mrr@1000"], 1.0 / 50.0, rel_tol=1e-6)
    assert m["recall@1000"] == 1.0
    assert m["recall@100"] == 1.0
    assert m["success@10"] == 0.0

def test_single_query_metrics_rank_500():
    retrieved = [f"doc_{i}" for i in range(1, 1001)]
    m = compute_single_query_metrics(retrieved, "doc_500", max_k=1000)
    assert m["gold_rank"] == 500.0
    assert math.isclose(m["ndcg@1000"], 1.0 / math.log2(501), rel_tol=1e-6)
    assert math.isclose(m["mrr@1000"], 1.0 / 500.0, rel_tol=1e-6)
    assert m["recall@1000"] == 1.0
    assert m["recall@100"] == 0.0
    assert m["success@10"] == 0.0

def test_single_query_metrics_not_found():
    retrieved = [f"doc_{i}" for i in range(1, 101)]
    m = compute_single_query_metrics(retrieved, "non_existent_doc", max_k=1000)
    assert m["gold_rank"] == float("inf")
    assert m["ndcg@1000"] == 0.0
    assert m["mrr@1000"] == 0.0
    assert m["recall@1000"] == 0.0
    assert m["recall@100"] == 0.0
    assert m["success@10"] == 0.0

def test_evaluate_run_aggregation():
    run = {
        "1": [("doc_A", 1.0), ("doc_B", 0.8)],  # gold "doc_A" -> rank 1 (NDCG=1.0)
        "2": [("doc_X", 1.0), ("doc_Y", 0.5), ("doc_B", 0.2)],  # gold "doc_B" -> rank 3 (NDCG=0.5)
        "3": [("doc_Z", 1.0)],  # gold "doc_C" -> not found (NDCG=0.0)
    }
    qrels = {
        "1": "doc_A",
        "2": "doc_B",
        "3": "doc_C",
    }
    means, per_q, qids = evaluate_run(run, qrels, max_k=1000)
    assert qids == ["1", "2", "3"]
    expected_ndcg = (1.0 + 0.5 + 0.0) / 3.0
    assert math.isclose(means["ndcg@1000"], expected_ndcg, rel_tol=1e-6)
    expected_mrr = (1.0 + (1.0 / 3.0) + 0.0) / 3.0
    assert math.isclose(means["mrr@1000"], expected_mrr, rel_tol=1e-6)
    expected_r1000 = (1.0 + 1.0 + 0.0) / 3.0
    assert math.isclose(means["recall@1000"], expected_r1000, rel_tol=1e-6)
    assert math.isclose(means["recall@100"], expected_r1000, rel_tol=1e-6)
    assert math.isclose(means["success@10"], expected_r1000, rel_tol=1e-6)

def test_trec_run_io(tmp_path):
    run_file = tmp_path / "test.run"
    run_dict = {
        "1": [("doc_A", 12.5), ("doc_B", 8.2)],
        "2": [("doc_C", 5.0)],
    }
    write_trec_run(run_dict, run_file, run_name="test_sys")
    loaded = read_trec_run(run_file)
    assert len(loaded) == 2
    assert loaded["1"] == [("doc_A", 12.5), ("doc_B", 8.2)]
    assert loaded["2"] == [("doc_C", 5.0)]

def test_bootstrap_test():
    rng = np.random.RandomState(42)
    scores_a = rng.uniform(0.3, 0.7, size=150)
    # System B is significantly worse by 0.15
    scores_b = np.clip(scores_a - 0.15 + rng.normal(0, 0.02, size=150), 0.0, 1.0)
    
    res = paired_bootstrap_test(scores_a, scores_b, num_resamples=5000, seed=42)
    assert res["mean_diff"] > 0.10
    assert res["ci_lower"] > 0.0
    assert res["p_value"] < 0.01

    # Identical systems
    res_ident = paired_bootstrap_test(scores_a, scores_a, num_resamples=5000, seed=42)
    assert math.isclose(res_ident["mean_diff"], 0.0, abs_tol=1e-6)
    assert res_ident["ci_lower"] <= 0.0 <= res_ident["ci_upper"]
    assert res_ident["p_value"] == 1.0
