import numpy as np
import pytest
from ltr.dataset import LTRDatasetBuilder, STANDARD_FEATURE_NAMES, TOT_FEATURE_NAMES

def test_ltr_feature_builder_missing_from_list():
    builder = LTRDatasetBuilder(candidate_k=100)
    builder.corpus_lookup = {
        "docA": {"title": "The Great Adventure", "text": "A wonderful film about space exploration."},
        "docB": {"title": "Mystery Night", "text": "A detective solves a murder in London."},
    }

    # Query with hedging and negation
    query = "I think maybe not the one in space, but about a detective in London"
    bm25_list = [("docA", 15.0)]  # docB missing from BM25
    dense_list = [("docB", 0.88), ("docA", 0.75)]  # docA and docB in dense

    cands, X_std, X_tot, y = builder.build_features_for_query(
        qid="1",
        query_text=query,
        bm25_list=bm25_list,
        dense_list=dense_list,
        gold_doc_id="docB"
    )

    assert len(cands) == 2
    assert cands == ["docA", "docB"]
    assert len(STANDARD_FEATURE_NAMES) == 13
    assert len(TOT_FEATURE_NAMES) == 18
    assert X_std.shape == (2, 13)
    assert X_tot.shape == (2, 18)
    assert y.tolist() == [0, 1]

    # Inspect docB (missing from BM25)
    # Row 1 is docB
    docB_std = X_std[1]
    # docB BM25 score should be 0
    assert docB_std[0] == 0.0
    # docB BM25 rank should be default_rank = k + 1 = 101
    assert docB_std[2] == 101.0
    # docB Dense rank should be 1
    assert docB_std[3] == 1.0
    # Retriever agreement should be 0.0 for docB (only in dense)
    assert docB_std[11] == 0.0

    # Inspect docA (in both)
    docA_std = X_std[0]
    # Agreement should be 1.0
    assert docA_std[11] == 1.0

def test_ltr_feature_margins_top1():
    builder = LTRDatasetBuilder(candidate_k=100)
    bm25_list = [("docA", 20.0), ("docB", 15.0), ("docC", 10.0)]
    dense_list = [("docA", 0.90), ("docB", 0.80)]

    cands, X_std, _, _ = builder.build_features_for_query(
        qid="2",
        query_text="Simple query",
        bm25_list=bm25_list,
        dense_list=dense_list
    )

    # docA is top-1 in BM25: margin_top1 = 20 - 20 = 0.0
    assert X_std[0][4] == pytest.approx(0.0)
    # docB is rank-2 in BM25: margin_top1 = 15 - 20 = -5.0
    assert X_std[1][4] == pytest.approx(-5.0)
    # docA margin to next = 20 - 15 = 5.0
    assert X_std[0][6] == pytest.approx(5.0)

