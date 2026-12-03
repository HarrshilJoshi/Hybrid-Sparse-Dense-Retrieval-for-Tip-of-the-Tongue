"""
Phase 4: Fusion Baselines (E3, E4, E5).
Implements:
  - E3: Fixed-weight linear score fusion with per-query Min-Max normalization.
  - E4: Plain Reciprocal Rank Fusion (RRF) with alpha=0.5 across k in {10, 30, 60, 100}.
  - E5: Round-Robin merging of the two ranked lists (interleaved with deduplication).

Tunes all hyperparameters (alpha and k) strictly on the DEV split.
Evaluates on Train and Dev splits (Test split is strictly held out until Phase 8).
"""
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import evaluate_run, paired_bootstrap_test, write_trec_run

def min_max_normalize_scores(run_dict: Dict[str, List[Tuple[str, float]]]) -> Dict[str, Dict[str, float]]:
    """
    Performs per-query Min-Max score normalization.
    Returns: qid -> {doc_id: normalized_score in [0, 1]}
    """
    norm_runs = {}
    for qid, doc_list in run_dict.items():
        if not doc_list:
            norm_runs[qid] = {}
            continue
        scores = [s for _, s in doc_list]
        s_min, s_max = min(scores), max(scores)
        
        q_norm = {}
        if s_max > s_min:
            for d, s in doc_list:
                q_norm[d] = (s - s_min) / (s_max - s_min)
        else:
            for d, s in doc_list:
                q_norm[d] = 1.0
        norm_runs[qid] = q_norm
    return norm_runs

def linear_score_fusion(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    alpha: float,
    max_k: int = config.TOP_K_RETRIEVAL
) -> Dict[str, List[Tuple[str, float]]]:
    """
    E3: Fixed-weight linear score fusion:
    score(d|q) = alpha * s_norm_BM25(d|q) + (1 - alpha) * s_norm_dense(d|q)
    """
    bm25_norm = min_max_normalize_scores(bm25_run)
    dense_norm = min_max_normalize_scores(dense_run)
    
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

def rrf_fusion(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    k: int = 60,
    alpha: float = 0.5,
    max_k: int = config.TOP_K_RETRIEVAL
) -> Dict[str, List[Tuple[str, float]]]:
    """
    E4: Reciprocal Rank Fusion:
    score(d|q) = alpha / (k + rank_BM25(d)) + (1 - alpha) / (k + rank_dense(d))
    For plain RRF, alpha = 0.5.
    Ranks are 1-indexed. If not retrieved in top-1000, reciprocal score is 0.
    """
    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    fused_run = {}

    for qid in all_qids:
        b_list = bm25_run.get(qid, [])
        d_list = dense_run.get(qid, [])

        b_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(b_list, 1)}
        d_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(d_list, 1)}
        all_docs = set(b_ranks.keys()) | set(d_ranks.keys())

        scored_docs = []
        for doc_id in all_docs:
            score = 0.0
            if doc_id in b_ranks:
                score += alpha / (k + b_ranks[doc_id])
            if doc_id in d_ranks:
                score += (1.0 - alpha) / (k + d_ranks[doc_id])
            scored_docs.append((doc_id, score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        fused_run[qid] = scored_docs[:max_k]

    return fused_run

def round_robin_merge(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    max_k: int = config.TOP_K_RETRIEVAL
) -> Dict[str, List[Tuple[str, float]]]:
    """
    E5: Round-Robin merge of BM25 and Dense lists.
    Interleaves rank 1 from BM25, rank 1 from Dense, rank 2 from BM25, etc.
    Deduplicates keeping the first occurrence.
    """
    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    merged_run = {}

    for qid in all_qids:
        b_docs = [d for d, _ in bm25_run.get(qid, [])]
        d_docs = [d for d, _ in dense_run.get(qid, [])]

        seen: Set[str] = set()
        merged_docs: List[Tuple[str, float]] = []
        max_len = max(len(b_docs), len(d_docs))

        for i in range(max_len):
            if i < len(b_docs):
                d = b_docs[i]
                if d not in seen:
                    seen.add(d)
                    # Pseudo score based on merged rank
                    rank = len(merged_docs) + 1
                    merged_docs.append((d, 1.0 / rank))
                    if len(merged_docs) >= max_k:
                        break
            if i < len(d_docs):
                d = d_docs[i]
                if d not in seen:
                    seen.add(d)
                    rank = len(merged_docs) + 1
                    merged_docs.append((d, 1.0 / rank))
                    if len(merged_docs) >= max_k:
                        break

        merged_run[qid] = merged_docs

    return merged_run

def load_run_pkl(pkl_path: Path) -> Dict[str, List[Tuple[str, float]]]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def run_phase_4_fusion():
    print("=" * 80)
    print("PHASE 4: FUSION BASELINES (E3, E4, E5)")
    print("=" * 80)

    # Load baseline runs for Train and Dev
    bm25_train = load_run_pkl(config.RUNS_DIR / "bm25_train.pkl")
    bm25_dev   = load_run_pkl(config.RUNS_DIR / "bm25_dev.pkl")
    dense_train = load_run_pkl(config.RUNS_DIR / "dense_train.pkl")
    dense_dev   = load_run_pkl(config.RUNS_DIR / "dense_dev.pkl")

    print(f"Loaded BM25 and Dense runs for Train (150 q) and Dev (150 q).")

    # -------------------------------------------------------------
    # 1. Tuning E3 (Linear Score Fusion) on DEV
    # -------------------------------------------------------------
    print("\n--- 1. Tuning E3: Fixed-Weight Linear Score Fusion on DEV ---")
    alpha_grid = config.ALPHA_GRID  # [0.0, 0.1, ..., 1.0]
    best_alpha = 0.5
    best_alpha_ndcg = -1.0
    alpha_dev_results = {}

    for a in alpha_grid:
        fused_dev = linear_score_fusion(bm25_dev, dense_dev, alpha=a)
        means, _, _ = evaluate_run(fused_dev, config.DEV_QRELS)
        alpha_dev_results[a] = means
        print(f"  alpha={a:.1f} | NDCG@1000={means['ndcg@1000']:.4f} | MRR={means['mrr@1000']:.4f} | R@1000={means['recall@1000']:.4f} | R@100={means['recall@100']:.4f}")
        if means["ndcg@1000"] > best_alpha_ndcg:
            best_alpha_ndcg = means["ndcg@1000"]
            best_alpha = a

    print(f"\n>>> Best E3 Alpha on DEV: alpha* = {best_alpha:.1f} (NDCG@1000 = {best_alpha_ndcg:.4f}) <<<")

    # -------------------------------------------------------------
    # 2. Tuning E4 (Plain RRF) on DEV
    # -------------------------------------------------------------
    print("\n--- 2. Tuning E4: Reciprocal Rank Fusion (Plain RRF, alpha=0.5) on DEV ---")
    k_grid = config.RRF_K_GRID  # [10, 30, 60, 100]
    best_k = 60
    best_k_ndcg = -1.0
    k_dev_results = {}

    for k in k_grid:
        rrf_dev = rrf_fusion(bm25_dev, dense_dev, k=k, alpha=0.5)
        means, _, _ = evaluate_run(rrf_dev, config.DEV_QRELS)
        k_dev_results[k] = means
        print(f"  k={k:>3} | NDCG@1000={means['ndcg@1000']:.4f} | MRR={means['mrr@1000']:.4f} | R@1000={means['recall@1000']:.4f} | R@100={means['recall@100']:.4f}")
        if means["ndcg@1000"] > best_k_ndcg:
            best_k_ndcg = means["ndcg@1000"]
            best_k = k

    print(f"\n>>> Best E4 k on DEV: k* = {best_k} (NDCG@1000 = {best_k_ndcg:.4f}) <<<")

    # -------------------------------------------------------------
    # 3. Generating and Evaluating Final Runs on Train & Dev
    # -------------------------------------------------------------
    print("\n--- 3. Generating Final Runs with Tuned Parameters (Train & Dev) ---")
    
    # E3: Linear Score Fusion with best_alpha
    e3_train = linear_score_fusion(bm25_train, dense_train, alpha=best_alpha)
    e3_dev   = linear_score_fusion(bm25_dev,   dense_dev,   alpha=best_alpha)
    write_trec_run(e3_train, config.RUNS_DIR / "fusion_linear_train.run", run_name=f"linear_alpha_{best_alpha}")
    write_trec_run(e3_dev,   config.RUNS_DIR / "fusion_linear_dev.run",   run_name=f"linear_alpha_{best_alpha}")
    with open(config.RUNS_DIR / "fusion_linear_train.pkl", "wb") as f:
        pickle.dump(e3_train, f)
    with open(config.RUNS_DIR / "fusion_linear_dev.pkl", "wb") as f:
        pickle.dump(e3_dev, f)

    # E4: Plain RRF with best_k
    e4_train = rrf_fusion(bm25_train, dense_train, k=best_k, alpha=0.5)
    e4_dev   = rrf_fusion(bm25_dev,   dense_dev,   k=best_k, alpha=0.5)
    write_trec_run(e4_train, config.RUNS_DIR / "fusion_rrf_train.run", run_name=f"rrf_k_{best_k}")
    write_trec_run(e4_dev,   config.RUNS_DIR / "fusion_rrf_dev.run",   run_name=f"rrf_k_{best_k}")
    with open(config.RUNS_DIR / "fusion_rrf_train.pkl", "wb") as f:
        pickle.dump(e4_train, f)
    with open(config.RUNS_DIR / "fusion_rrf_dev.pkl", "wb") as f:
        pickle.dump(e4_dev, f)

    # E5: Round-Robin Merge
    e5_train = round_robin_merge(bm25_train, dense_train)
    e5_dev   = round_robin_merge(bm25_dev,   dense_dev)
    write_trec_run(e5_train, config.RUNS_DIR / "fusion_roundrobin_train.run", run_name="round_robin")
    write_trec_run(e5_dev,   config.RUNS_DIR / "fusion_roundrobin_dev.run",   run_name="round_robin")
    with open(config.RUNS_DIR / "fusion_roundrobin_train.pkl", "wb") as f:
        pickle.dump(e5_train, f)
    with open(config.RUNS_DIR / "fusion_roundrobin_dev.pkl", "wb") as f:
        pickle.dump(e5_dev, f)

    # -------------------------------------------------------------
    # 4. Evaluation & Statistical Testing
    # -------------------------------------------------------------
    systems = {
        "E1 BM25": (bm25_train, bm25_dev),
        "E2 Dense": (dense_train, dense_dev),
        f"E3 Score Fusion (alpha={best_alpha:.1f})": (e3_train, e3_dev),
        f"E4 RRF (k={best_k})": (e4_train, e4_dev),
        "E5 Round-Robin": (e5_train, e5_dev),
    }

    results_table = {"train": {}, "dev": {}}

    for split, qrel_path in [("train", config.TRAIN_QRELS), ("dev", config.DEV_QRELS)]:
        print(f"\n=======================================================")
        print(f"METRICS SUMMARY TABLE: {split.upper()} SPLIT")
        print(f"{'System':<30} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'Recall@1000':<11} | {'Recall@100':<10} | {'Success@10':<10}")
        print("-" * 90)

        for sys_name, (run_tr, run_dv) in systems.items():
            run_data = run_tr if split == "train" else run_dv
            means, per_q, _ = evaluate_run(run_data, qrel_path)
            results_table[split][sys_name] = {
                "means": means,
                "per_query_ndcg": per_q["ndcg@1000"]
            }
            print(f"{sys_name:<30} | {means['ndcg@1000']:<10.4f} | {means['mrr@1000']:<10.4f} | {means['recall@1000']:<11.4f} | {means['recall@100']:<10.4f} | {means['success@10']:<10.4f}")

    # Bootstrap testing on DEV split (comparing fusion systems against E1 BM25)
    print("\n--- 5. Statistical Significance on DEV (Paired Bootstrap, 10k resamples) ---")
    bm25_dev_ndcg = results_table["dev"]["E1 BM25"]["per_query_ndcg"]

    for sys_name in [f"E3 Score Fusion (alpha={best_alpha:.1f})", f"E4 RRF (k={best_k})", "E5 Round-Robin"]:
        sys_ndcg = results_table["dev"][sys_name]["per_query_ndcg"]
        boot = paired_bootstrap_test(sys_ndcg, bm25_dev_ndcg, num_resamples=10000, seed=config.RANDOM_SEED)
        print(f"  {sys_name} vs E1 BM25:")
        print(f"    Mean Diff: {boot['mean_diff']:+.4f} | 95% CI: [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}] | p-value: {boot['p_value']:.4f}")

    # Save summary metrics to results/
    metrics_export = {
        "best_alpha": best_alpha,
        "best_k": best_k,
        "alpha_grid_dev": {str(a): m for a, m in alpha_dev_results.items()},
        "k_grid_dev": {str(k): m for k, m in k_dev_results.items()},
        "train_metrics": {s: d["means"] for s, d in results_table["train"].items()},
        "dev_metrics": {s: d["means"] for s, d in results_table["dev"].items()}
    }

    out_json = config.RESULTS_DIR / "fusion_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2)
    print(f"\nSaved Phase 4 fusion metrics to: {out_json}")
    print("=" * 80)
    print("PHASE 4 FUSION BASELINES COMPLETE (TEST SET STRICTLY HELD OUT)")
    print("=" * 80)

if __name__ == "__main__":
    run_phase_4_fusion()
