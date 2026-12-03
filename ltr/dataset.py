import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from configs.config_loader import get_config
from src.features import HEDGE_LEXICON, NEGATION_REGEX, count_hedges, has_negation

STANDARD_FEATURE_NAMES = [
    "bm25_score",
    "dense_score",
    "bm25_rank",
    "dense_rank",
    "bm25_margin_top1",
    "dense_margin_top1",
    "bm25_margin_next",
    "dense_margin_next",
    "title_token_overlap",
    "title_dense_similarity",
    "query_doc_token_coverage",
    "retriever_agreement",
    "rrf_score",
]

TOT_FEATURE_NAMES = STANDARD_FEATURE_NAMES + [
    "hedge_density",
    "hedge_count",
    "negation_present",
    "negation_count",
    "query_length_words",
]

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours"
}

def tokenize(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"\w+", text)]

class LTRDatasetBuilder:
    """
    Constructs query-candidate feature matrices and group structures for LambdaMART.
    """

    def __init__(
        self,
        candidate_k: int = 150,
        corpus_lookup: Optional[Dict[str, Dict[str, str]]] = None
    ):
        self.candidate_k = candidate_k
        self.corpus_lookup = corpus_lookup or {}

    def load_corpus_subset(self, corpus_path: Path, doc_ids: Set[str]) -> None:
        """Loads metadata and text for a specific subset of candidate doc_ids."""
        print(f"[LTR] Loading {len(doc_ids):,} candidate documents from corpus...")
        needed = set(str(d) for d in doc_ids)
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                if not needed:
                    break
                if not line.strip():
                    continue
                item = json.loads(line)
                did = str(item["doc_id"])
                if did in needed:
                    self.corpus_lookup[did] = {
                        "title": item.get("page_title", ""),
                        "text": item.get("text", "")[:3000]  # First 3000 chars sufficient for features
                    }
                    needed.remove(did)
        print(f"[LTR] Loaded {len(self.corpus_lookup):,} candidate document texts.")

    def build_features_for_query(
        self,
        qid: str,
        query_text: str,
        bm25_list: List[Tuple[str, float]],
        dense_list: List[Tuple[str, float]],
        gold_doc_id: Optional[str] = None,
        query_emb: Optional[np.ndarray] = None
    ) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
        """
        Builds feature matrix for a single query.
        Returns:
            candidate_doc_ids: List of candidate doc IDs
            X_standard: Feature matrix for LTR-standard (generic features)
            X_tot: Feature matrix for LTR-ToT (generic + uncertainty features)
            y: Binary relevance labels (1 if gold, else 0)
        """
        k = self.candidate_k
        default_rank = float(k + 1)

        # Truncate input lists to candidate_k
        b_cands = bm25_list[:k]
        d_cands = dense_list[:k]

        b_map = {doc_id: (rank, score) for rank, (doc_id, score) in enumerate(b_cands, 1)}
        d_map = {doc_id: (rank, score) for rank, (doc_id, score) in enumerate(d_cands, 1)}

        # Union of candidate doc_ids (order preserved by rank)
        seen = set()
        candidates: List[str] = []
        for doc_id, _ in b_cands:
            if doc_id not in seen:
                seen.add(doc_id)
                candidates.append(doc_id)
        for doc_id, _ in d_cands:
            if doc_id not in seen:
                seen.add(doc_id)
                candidates.append(doc_id)

        # Baseline reference scores
        b_top1_score = b_cands[0][1] if b_cands else 0.0
        d_top1_score = d_cands[0][1] if d_cands else 0.0

        # Query token representations
        q_tokens = tokenize(query_text)
        q_content_tokens = [w for w in q_tokens if w not in STOPWORDS]
        if not q_content_tokens:
            q_content_tokens = q_tokens or [""]
        q_content_set = set(q_content_tokens)

        # Query-level uncertainty features
        word_count = len(q_tokens)
        h_cnt = count_hedges(query_text)
        h_density = h_cnt / max(word_count, 1)
        neg_pres = has_negation(query_text)
        neg_cnt = len(NEGATION_REGEX.findall(query_text))

        rows_standard = []
        rows_tot = []
        labels = []

        for c_idx, doc_id in enumerate(candidates):
            # BM25 features
            if doc_id in b_map:
                b_rank, b_score = b_map[doc_id]
                b_margin_top1 = b_score - b_top1_score
                # Margin to next document
                if b_rank < len(b_cands):
                    b_margin_next = b_score - b_cands[b_rank][1]
                else:
                    b_margin_next = 0.0
                in_b = 1.0
            else:
                b_rank = default_rank
                b_score = 0.0
                b_margin_top1 = -b_top1_score if b_top1_score > 0 else -10.0
                b_margin_next = 0.0
                in_b = 0.0

            # Dense features
            if doc_id in d_map:
                d_rank, d_score = d_map[doc_id]
                d_margin_top1 = d_score - d_top1_score
                if d_rank < len(d_cands):
                    d_margin_next = d_score - d_cands[d_rank][1]
                else:
                    d_margin_next = 0.0
                in_d = 1.0
            else:
                d_rank = default_rank
                d_score = 0.0
                d_margin_top1 = -d_top1_score if d_top1_score > 0 else -1.0
                d_margin_next = 0.0
                in_d = 0.0

            # Agreement & RRF
            agreement = 1.0 if (in_b and in_d) else 0.0
            rrf_score = (1.0 / (60.0 + b_rank)) + (1.0 / (60.0 + d_rank))

            # Document text features
            doc_info = self.corpus_lookup.get(doc_id, {})
            title_text = doc_info.get("title", "")
            body_text = doc_info.get("text", "")

            # Title token overlap
            t_tokens = set(tokenize(title_text))
            title_overlap = len(q_content_set & t_tokens) / max(len(q_content_set), 1)

            # Query-doc token coverage
            d_tokens = set(tokenize(f"{title_text} {body_text}"))
            token_coverage = len(q_content_set & d_tokens) / max(len(q_content_set), 1)

            # Title similarity (heuristic Jaccard + dense proxy)
            title_sim = title_overlap

            # Standard feature vector
            feat_std = [
                float(b_score),
                float(d_score),
                float(b_rank),
                float(d_rank),
                float(b_margin_top1),
                float(d_margin_top1),
                float(b_margin_next),
                float(d_margin_next),
                float(title_overlap),
                float(title_sim),
                float(token_coverage),
                float(agreement),
                float(rrf_score),
            ]

            # ToT feature vector (adds query uncertainty features)
            feat_tot = feat_std + [
                float(h_density),
                float(h_cnt),
                float(neg_pres),
                float(neg_cnt),
                float(word_count),
            ]

            rows_standard.append(feat_std)
            rows_tot.append(feat_tot)

            # Relevance target
            is_relevant = 1 if (gold_doc_id is not None and str(doc_id) == str(gold_doc_id)) else 0
            labels.append(is_relevant)

        return (
            candidates,
            np.array(rows_standard, dtype=np.float32),
            np.array(rows_tot, dtype=np.float32),
            np.array(labels, dtype=np.int32)
        )

