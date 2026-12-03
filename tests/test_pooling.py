import pytest
from retrievers.pooling import aggregate_passages_to_articles

def test_aggregate_max_pooling():
    passage_hits = [
        ("docA_p0", 0.95),
        ("docB_p0", 0.90),
        ("docA_p1", 0.98),
        ("docC_p0", 0.85),
        ("docB_p1", 0.88),
    ]
    passage_to_doc = {
        "docA_p0": "docA",
        "docA_p1": "docA",
        "docB_p0": "docB",
        "docB_p1": "docB",
        "docC_p0": "docC",
    }
    aggregated = aggregate_passages_to_articles(passage_hits, passage_to_doc, strategy="max")
    assert len(aggregated) == 3
    # docA max is 0.98
    # docB max is 0.90
    # docC max is 0.85
    assert aggregated[0] == ("docA", 0.98)
    assert aggregated[1] == ("docB", 0.90)
    assert aggregated[2] == ("docC", 0.85)

def test_aggregate_mean_top2_pooling():
    passage_hits = [
        ("docA_p0", 0.90),
        ("docA_p1", 0.80),
        ("docA_p2", 0.70),
        ("docB_p0", 0.86),  # single passage for docB
    ]
    passage_to_doc = {
        "docA_p0": "docA",
        "docA_p1": "docA",
        "docA_p2": "docA",
        "docB_p0": "docB",
    }
    aggregated = aggregate_passages_to_articles(passage_hits, passage_to_doc, strategy="mean_top2")
    # docA top 2 mean = (0.90 + 0.80) / 2 = 0.85
    # docB top 2 mean = 0.86 (only 1 passage)
    assert len(aggregated) == 2
    assert aggregated[0][0] == "docB"
    assert aggregated[0][1] == pytest.approx(0.86)
    assert aggregated[1][0] == "docA"
    assert aggregated[1][1] == pytest.approx(0.85)
