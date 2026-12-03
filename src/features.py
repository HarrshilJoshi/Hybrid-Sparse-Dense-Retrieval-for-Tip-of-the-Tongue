"""
Feature extraction module for Phase 6 Adaptive Weighting (E7, E8).
Extracts linguistic, query-text, and retrieval features WITHOUT gold relevance labels.
Also provides gold sentence-annotation features strictly for the ablation experiment.
"""
import re
from typing import Dict, List, Tuple
import numpy as np

# Curated lexicon of ~40 hedge phrases indicative of tip-of-the-tongue uncertainty
HEDGE_LEXICON = [
    "i think", "i believe", "maybe", "perhaps", "not sure", "probably",
    "i vaguely remember", "might have been", "could have been", "may have been",
    "if i remember", "as i recall", "i don't recall", "i don't remember",
    "if i recall", "i'm pretty sure", "i'm not sure", "possibly", "somewhat",
    "kind of", "sort of", "i seem to remember", "something like",
    "along the lines of", "around the lines of", "fuzzy memory", "i guess",
    "i suppose", "it might be", "it could be", "can't remember", "can't recall",
    "faint memory", "vaguely", "memory is hazy", "approximate", "or something",
    "or so", "around that time", "i think it was", "fairly certain", "i assume"
]

# Negation words and tokens
NEGATION_REGEX = re.compile(r"\b(?:not|no|never|without|neither|nor|none|nobody|nowhere)\b|n't\b", re.IGNORECASE)

def count_hedges(text: str) -> int:
    """Counts occurrences of hedge phrases from the curated hedge lexicon."""
    text_lower = text.lower()
    count = 0
    for phrase in HEDGE_LEXICON:
        count += text_lower.count(phrase)
    return count

def has_negation(text: str) -> int:
    """Returns 1 if negation word/token is present, else 0."""
    return 1 if NEGATION_REGEX.search(text) else 0

def extract_query_text_features(raw_text: str) -> Dict[str, float]:
    """
    Computes linguistic and structural features from raw query text.
    """
    words = re.findall(r"\w+", raw_text)
    word_count = len(words)
    hedge_cnt = count_hedges(raw_text)
    neg_present = has_negation(raw_text)
    
    return {
        "word_count": float(word_count),
        "hedge_count": float(hedge_cnt),
        "hedge_density": float(hedge_cnt / max(word_count, 1)),
        "negation_present": float(neg_present),
    }

def extract_retrieval_features(
    bm25_list: List[Tuple[str, float]],
    dense_list: List[Tuple[str, float]]
) -> Dict[str, float]:
    """
    Computes cross-system retrieval output features WITHOUT gold labels.
    - BM25 top-1 score and score gap (s1 - s2)
    - Dense top-1 score and score gap (s1 - s2)
    - Top-20 Jaccard overlap
    - Top-1 agreement flag
    """
    # BM25 features
    if bm25_list:
        b_top1 = bm25_list[0][1]
        b_gap = (bm25_list[0][1] - bm25_list[1][1]) if len(bm25_list) > 1 else bm25_list[0][1]
    else:
        b_top1, b_gap = 0.0, 0.0

    # Dense features
    if dense_list:
        d_top1 = dense_list[0][1]
        d_gap = (dense_list[0][1] - dense_list[1][1]) if len(dense_list) > 1 else dense_list[0][1]
    else:
        d_top1, d_gap = 0.0, 0.0

    # Top-20 Jaccard overlap
    b_top20 = set([d for d, _ in bm25_list[:20]])
    d_top20 = set([d for d, _ in dense_list[:20]])
    union_len = len(b_top20 | d_top20)
    jaccard_top20 = len(b_top20 & d_top20) / union_len if union_len > 0 else 0.0

    # Top-1 docid agreement
    b_top1_doc = bm25_list[0][0] if bm25_list else None
    d_top1_doc = dense_list[0][0] if dense_list else None
    top1_agree = 1.0 if (b_top1_doc and d_top1_doc and b_top1_doc == d_top1_doc) else 0.0

    return {
        "bm25_top1_score": float(b_top1),
        "bm25_gap": float(b_gap),
        "dense_top1_score": float(d_top1),
        "dense_gap": float(d_gap),
        "top20_jaccard": float(jaccard_top20),
        "top1_agree": float(top1_agree),
    }

def extract_annotation_features(sentence_annotations: List[Dict]) -> Dict[str, float]:
    """
    Extracts features from gold sentence annotations (for ablation ONLY).
    NOT available in a real retrieval system at test time.
    """
    if not sentence_annotations:
        return {
            "ann_hedge_ratio": 0.0,
            "ann_negation_ratio": 0.0,
            "ann_plot_ratio": 0.0,
            "ann_scene_ratio": 0.0,
        }

    n_sentences = len(sentence_annotations)
    hedging_count = 0
    negation_count = 0
    plot_count = 0
    scene_count = 0

    for sent in sentence_annotations:
        labels = sent.get("labels", {})
        if labels.get("hedging", False):
            hedging_count += 1
        movie_labels = labels.get("movie", {})
        if isinstance(movie_labels, dict):
            if movie_labels.get("negation", False):
                negation_count += 1
            if movie_labels.get("plot", False):
                plot_count += 1
            if movie_labels.get("scene", False):
                scene_count += 1

    return {
        "ann_hedge_ratio": float(hedging_count / n_sentences),
        "ann_negation_ratio": float(negation_count / n_sentences),
        "ann_plot_ratio": float(plot_count / n_sentences),
        "ann_scene_ratio": float(scene_count / n_sentences),
    }

def build_feature_dict(
    query_obj: Dict,
    bm25_list: List[Tuple[str, float]],
    dense_list: List[Tuple[str, float]],
    include_annotations: bool = False
) -> Dict[str, float]:
    """
    Constructs the complete feature dictionary for a single query.
    """
    title = (query_obj.get("title") or "").strip()
    text = (query_obj.get("text") or "").strip()
    full_text = f"{title} {text}".strip()

    feat = {}
    feat.update(extract_query_text_features(full_text))
    feat.update(extract_retrieval_features(bm25_list, dense_list))

    if include_annotations:
        feat.update(extract_annotation_features(query_obj.get("sentence_annotations", [])))

    return feat
