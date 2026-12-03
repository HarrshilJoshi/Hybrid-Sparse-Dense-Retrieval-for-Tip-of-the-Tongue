import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np

import config

def load_qrels(qrels_path: Union[str, Path]) -> Dict[str, str]:
    """
    Loads TREC-format qrels file.
    Expected format: qid 0 doc_id rel
    Returns dict mapping qid (str) -> gold doc_id (str).
    Only records positive relevance (rel > 0).
    """
    qrels = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 4:
                qid, _, docid, rel = parts[0], parts[1], parts[2], parts[3]
                if int(rel) > 0:
                    qrels[str(qid)] = str(docid)
    return qrels

def read_trec_run(run_path: Union[str, Path]) -> Dict[str, List[Tuple[str, float]]]:
    """
    Reads a TREC run file.
    Expected format: qid Q0 doc_id rank score run_name
    Returns dict: qid -> list of (doc_id, score), sorted descending by score / ascending rank.
    """
    runs = {}
    with open(run_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 6:
                qid, _, docid, rank, score, _ = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
                qid_str = str(qid)
                if qid_str not in runs:
                    runs[qid_str] = []
                runs[qid_str].append((str(docid), float(score)))
    
    # Sort each query's list descending by score
    for qid in runs:
        runs[qid].sort(key=lambda x: x[1], reverse=True)
    return runs

def write_trec_run(
    run_dict: Dict[str, List[Tuple[str, float]]],
    output_path: Union[str, Path],
    run_name: str = "run",
    max_k: int = 1000
) -> None:
    """
    Writes ranked retrieval results to a TREC run file.
    Format: qid Q0 doc_id rank score run_name
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        for qid in sorted(run_dict.keys(), key=lambda x: int(x) if x.isdigit() else x):
            docs = run_dict[qid][:max_k]
            for rank, (doc_id, score) in enumerate(docs, 1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {run_name}\n")

def compute_single_query_metrics(
    retrieved_doc_ids: List[str],
    gold_doc_id: str,
    max_k: int = 1000
) -> Dict[str, float]:
    """
    Computes IR metrics for a single query with exactly 1 relevant document.
    - NDCG@1000 = 1 / log2(r + 1) if r <= 1000 else 0 (IDCG = 1.0)
    - MRR@1000 = 1 / r if r <= 1000 else 0
    - Recall@1000 = 1 if r <= 1000 else 0
    - Recall@100 = 1 if r <= 100 else 0
    - Success@10 = 1 if r <= 10 else 0
    where r is 1-indexed rank of gold_doc_id in retrieved_doc_ids.
    """
    gold_str = str(gold_doc_id)
    retrieved_subset = [str(d) for d in retrieved_doc_ids[:max_k]]
    
    try:
        rank = retrieved_subset.index(gold_str) + 1  # 1-indexed rank
    except ValueError:
        rank = None

    if rank is not None and rank <= max_k:
        ndcg1000 = 1.0 / math.log2(rank + 1)
        mrr1000 = 1.0 / rank
        recall1000 = 1.0
        recall100 = 1.0 if rank <= 100 else 0.0
        success10 = 1.0 if rank <= 10 else 0.0
    else:
        ndcg1000 = 0.0
        mrr1000 = 0.0
        recall1000 = 0.0
        recall100 = 0.0
        success10 = 0.0

    return {
        "ndcg@1000": ndcg1000,
        "mrr@1000": mrr1000,
        "recall@1000": recall1000,
        "recall@100": recall100,
        "success@10": success10,
        "gold_rank": float(rank) if rank is not None else float("inf"),
    }

def evaluate_run(
    run: Union[str, Path, Dict[str, List[Tuple[str, float]]]],
    qrels: Union[str, Path, Dict[str, str]],
    max_k: int = 1000
) -> Tuple[Dict[str, float], Dict[str, np.ndarray], List[str]]:
    """
    Evaluates a run against qrels.
    Returns:
      (mean_metrics_dict, per_query_arrays_dict, sorted_qids_list)
    """
    if isinstance(run, (str, Path)):
        run_data = read_trec_run(run)
    else:
        run_data = run

    if isinstance(qrels, (str, Path)):
        qrels_data = load_qrels(qrels)
    else:
        qrels_data = qrels

    qids = sorted(qrels_data.keys(), key=lambda x: int(x) if x.isdigit() else x)
    
    metric_names = ["ndcg@1000", "mrr@1000", "recall@1000", "recall@100", "success@10", "gold_rank"]
    per_query = {m: [] for m in metric_names}
    
    for qid in qids:
        gold_id = qrels_data[qid]
        retrieved = [doc_id for doc_id, _ in run_data.get(qid, [])]
        q_metrics = compute_single_query_metrics(retrieved, gold_id, max_k=max_k)
        for m in metric_names:
            per_query[m].append(q_metrics[m])
            
    per_query_arrays = {m: np.array(per_query[m], dtype=float) for m in metric_names}
    mean_metrics = {m: float(np.mean(per_query_arrays[m])) for m in metric_names if m != "gold_rank"}
    
    return mean_metrics, per_query_arrays, qids

def paired_bootstrap_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    num_resamples: int = 10000,
    seed: int = config.RANDOM_SEED
) -> Dict[str, float]:
    """
    Performs a paired two-sided bootstrap hypothesis test over queries.
    H0: Mean metric difference between system A and system B is 0.
    Returns:
      mean_diff: mean(scores_a) - mean(scores_b)
      ci_lower: 2.5 percentile of bootstrap differences
      ci_upper: 97.5 percentile of bootstrap differences
      p_value: two-sided bootstrap p-value
    """
    assert len(scores_a) == len(scores_b), "System score arrays must have matching length"
    n = len(scores_a)
    delta_obs = float(np.mean(scores_a) - np.mean(scores_b))
    
    diffs = scores_a - scores_b
    rng = np.random.RandomState(seed)
    
    # Generate bootstrap indices of shape (num_resamples, n)
    indices = rng.randint(0, n, size=(num_resamples, n))
    boot_diffs = diffs[indices]
    boot_means = np.mean(boot_diffs, axis=1)
    
    ci_lower = float(np.percentile(boot_means, 2.5))
    ci_upper = float(np.percentile(boot_means, 97.5))
    
    # Shifted bootstrap test for H0: mean = 0
    shifted_means = boot_means - delta_obs
    p_val = float(np.mean(np.abs(shifted_means) >= np.abs(delta_obs)))
    
    return {
        "mean_diff": delta_obs,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_val,
    }
