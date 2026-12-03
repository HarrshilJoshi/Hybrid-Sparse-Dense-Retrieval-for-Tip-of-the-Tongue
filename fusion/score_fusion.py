from typing import Dict, List, Literal, Tuple
import numpy as np

def normalize_run_scores(
    run_dict: Dict[str, List[Tuple[str, float]]],
    method: Literal["minmax", "zscore"] = "minmax"
) -> Dict[str, Dict[str, float]]:
    """
    Performs per-query score normalization.
    Returns: qid -> {doc_id: normalized_score}
    """
    norm_runs = {}
    for qid, doc_list in run_dict.items():
        if not doc_list:
            norm_runs[qid] = {}
            continue
        scores = np.array([s for _, s in doc_list], dtype=np.float32)
        
        q_norm = {}
        if method == "minmax":
            s_min, s_max = float(np.min(scores)), float(np.max(scores))
            if s_max > s_min:
                for d, s in doc_list:
                    q_norm[d] = float((s - s_min) / (s_max - s_min))
            else:
                for d, s in doc_list:
                    q_norm[d] = 1.0
        elif method == "zscore":
            s_mean, s_std = float(np.mean(scores)), float(np.std(scores))
            if s_std > 1e-6:
                for d, s in doc_list:
                    # Clip z-scores between -3 and +3, then map to [0, 1]
                    z = (s - s_mean) / s_std
                    q_norm[d] = float(1.0 / (1.0 + np.exp(-z)))  # sigmoid calibration
            else:
                for d, s in doc_list:
                    q_norm[d] = 0.5
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
        norm_runs[qid] = q_norm
    return norm_runs

def linear_score_fusion(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    alpha: float = 0.6,
    norm_method: Literal["minmax", "zscore"] = "minmax",
    max_k: int = 1000
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Combines BM25 and Dense scores with per-query normalized linear combination:
    score(d|q) = alpha * s_norm_BM25(d|q) + (1 - alpha) * s_norm_dense(d|q)
    """
    bm25_norm = normalize_run_scores(bm25_run, method=norm_method)
    dense_norm = normalize_run_scores(dense_run, method=norm_method)

    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    fused_run = {}

    for qid in all_qids:
        b_dict = bm25_norm.get(qid, {})
        d_dict = dense_norm.get(qid, {})
        all_docs = set(b_dict.keys()) | set(d_dict.keys())

        scored_docs = []
        for doc_id in all_docs:
            b_score = b_dict.get(doc_id, 0.0)
            d_score = d_dict.get(doc_id, 0.0)
            fused_score = alpha * b_score + (1.0 - alpha) * d_score
            scored_docs.append((doc_id, fused_score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        fused_run[qid] = scored_docs[:max_k]

    return fused_run

