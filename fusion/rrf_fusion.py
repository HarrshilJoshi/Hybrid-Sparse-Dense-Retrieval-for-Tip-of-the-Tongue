from typing import Dict, List, Optional, Tuple, Union
import numpy as np

def weighted_rrf_fusion(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    k: int = 10,
    alpha: Union[float, Dict[str, float]] = 0.5,
    max_k: int = 1000
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Executes Weighted Reciprocal Rank Fusion:
    score(d|q) = alpha(q) / (k + rank_BM25(d)) + (1 - alpha(q)) / (k + rank_dense(d))
    
    If alpha is float: fixed global weight.
    If alpha is dict: per-query alpha mapping qid -> alpha(q).
    """
    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    fused_run = {}

    for qid in all_qids:
        if isinstance(alpha, dict):
            alpha_q = float(alpha.get(qid, 0.5))
        else:
            alpha_q = float(alpha)

        b_list = bm25_run.get(qid, [])
        d_list = dense_run.get(qid, [])

        b_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(b_list, 1)}
        d_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(d_list, 1)}
        all_docs = set(b_ranks.keys()) | set(d_ranks.keys())

        scored_docs = []
        for doc_id in all_docs:
            score = 0.0
            if doc_id in b_ranks:
                score += alpha_q / (k + b_ranks[doc_id])
            if doc_id in d_ranks:
                score += (1.0 - alpha_q) / (k + d_ranks[doc_id])
            scored_docs.append((doc_id, score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        fused_run[qid] = scored_docs[:max_k]

    return fused_run

def tune_fixed_rrf_on_dev(
    bm25_dev: Dict[str, List[Tuple[str, float]]],
    dense_dev: Dict[str, List[Tuple[str, float]]],
    qrels_dev: Union[str, Dict[str, str]],
    k_grid: List[int] = [10, 30, 60, 100],
    alpha_grid: List[float] = [round(x * 0.1, 1) for x in range(11)]
) -> Tuple[int, float, float]:
    """
    Grid-search optimal (k*, alpha*) for fixed-weighted RRF on DEV split.
    Returns: (best_k, best_alpha, best_ndcg)
    """
    from eval.evaluator import evaluate_run

    best_k = 10
    best_alpha = 0.5
    best_ndcg = -1.0

    for k in k_grid:
        for a in alpha_grid:
            fused = weighted_rrf_fusion(bm25_dev, dense_dev, k=k, alpha=a)
            means, _, _ = evaluate_run(fused, qrels_dev)
            ndcg = means["ndcg@1000"]
            if ndcg > best_ndcg:
                best_ndcg = ndcg
                best_k = k
                best_alpha = a

    return best_k, best_alpha, best_ndcg

