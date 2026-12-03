import pytest
from fusion.rrf_fusion import weighted_rrf_fusion

def test_fixed_weighted_rrf_formula():
    bm25_run = {"q1": [("docA", 10.0), ("docB", 5.0)]}
    dense_run = {"q1": [("docB", 0.9), ("docA", 0.7)]}

    # With k=10, alpha=0.5:
    # docA: 0.5 / (10 + 1) + 0.5 / (10 + 2) = 0.5/11 + 0.5/12 = 0.04545 + 0.04167 = 0.08712
    # docB: 0.5 / (10 + 2) + 0.5 / (10 + 1) = 0.5/12 + 0.5/11 = 0.08712
    fused = weighted_rrf_fusion(bm25_run, dense_run, k=10, alpha=0.5)
    assert len(fused["q1"]) == 2
    assert fused["q1"][0][1] == pytest.approx(fused["q1"][1][1])

    # With alpha=0.9 (heavy BM25 preference):
    # docA: 0.9 / 11 + 0.1 / 12 = 0.08182 + 0.00833 = 0.09015
    # docB: 0.9 / 12 + 0.1 / 11 = 0.07500 + 0.00909 = 0.08409
    fused_sparse = weighted_rrf_fusion(bm25_run, dense_run, k=10, alpha=0.9)
    assert fused_sparse["q1"][0][0] == "docA"
    assert fused_sparse["q1"][1][0] == "docB"

def test_per_query_weighted_rrf():
    bm25_run = {
        "q1": [("docA", 10.0), ("docB", 5.0)],
        "q2": [("docA", 10.0), ("docB", 5.0)]
    }
    dense_run = {
        "q1": [("docB", 0.9), ("docA", 0.7)],
        "q2": [("docB", 0.9), ("docA", 0.7)]
    }
    # q1 prefers BM25 (0.9), q2 prefers Dense (0.1)
    alphas = {"q1": 0.9, "q2": 0.1}
    fused = weighted_rrf_fusion(bm25_run, dense_run, k=10, alpha=alphas)
    assert fused["q1"][0][0] == "docA"
    assert fused["q2"][0][0] == "docB"

