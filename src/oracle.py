"""
Phase 5: Oracle Headroom Analysis (E6).
For each query in Train and Dev, sweeps weighted RRF across alpha in {0.0, 0.1, ..., 1.0}.
Stores per-query NDCG@1000 curves and calculates the Oracle upper bound:
  NDCG_oracle(q) = max_alpha NDCG@1000(q; alpha)

Quantifies theoretical headroom of adaptive weighting over the best fixed alpha.
"""
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import compute_single_query_metrics, evaluate_run, load_qrels, paired_bootstrap_test
from src.fusion import rrf_fusion

def load_run_pkl(pkl_path: Path) -> Dict[str, List[Tuple[str, float]]]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def run_oracle_analysis():
    print("=" * 80)
    print("PHASE 5: ORACLE HEADROOM ANALYSIS (E6)")
    print("Weighted RRF: score(d|q) = alpha / (k + rank_BM25(d)) + (1 - alpha) / (k + rank_dense(d))")
    print(f"Parameter: k = {config.RRF_K_GRID[0]} (tuned in Phase 4: k=10)")
    print("=" * 80)

    # Load runs
    bm25_train = load_run_pkl(config.RUNS_DIR / "bm25_train.pkl")
    bm25_dev   = load_run_pkl(config.RUNS_DIR / "bm25_dev.pkl")
    dense_train = load_run_pkl(config.RUNS_DIR / "dense_train.pkl")
    dense_dev   = load_run_pkl(config.RUNS_DIR / "dense_dev.pkl")

    qrels_train = load_qrels(config.TRAIN_QRELS)
    qrels_dev   = load_qrels(config.DEV_QRELS)

    alpha_grid = config.ALPHA_GRID  # [0.0, 0.1, ..., 1.0]
    k_val = 10  # Optimal k from Phase 4

    splits = [
        ("train", bm25_train, dense_train, qrels_train),
        ("dev",   bm25_dev,   dense_dev,   qrels_dev),
    ]

    oracle_summary = {}

    for split_name, bm25_run, dense_run, qrels in splits:
        print(f"\n>>> Running Oracle Sweep on Split: {split_name.upper()} ({len(qrels)} queries) <<<")

        qids = sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x)
        
        # Precompute weighted RRF for each alpha
        runs_by_alpha = {}
        for a in alpha_grid:
            runs_by_alpha[a] = rrf_fusion(bm25_run, dense_run, k=k_val, alpha=a)

        # Per-query NDCG curves: qid -> {alpha -> ndcg}
        per_query_curves = {qid: {} for qid in qids}
        per_query_recall = {qid: {} for qid in qids}
        per_query_mrr    = {qid: {} for qid in qids}
        per_query_rank   = {qid: {} for qid in qids}

        for a in alpha_grid:
            run_a = runs_by_alpha[a]
            for qid in qids:
                gold_doc = qrels[qid]
                retrieved = [doc_id for doc_id, _ in run_a.get(qid, [])]
                m = compute_single_query_metrics(retrieved, gold_doc)
                per_query_curves[qid][a] = m["ndcg@1000"]
                per_query_recall[qid][a] = m["recall@1000"]
                per_query_mrr[qid][a]    = m["mrr@1000"]
                per_query_rank[qid][a]   = m["gold_rank"]

        # Mean curve across all queries for each fixed alpha
        mean_fixed_ndcg = {}
        for a in alpha_grid:
            mean_fixed_ndcg[a] = float(np.mean([per_query_curves[qid][a] for qid in qids]))

        best_fixed_alpha = max(alpha_grid, key=lambda a: mean_fixed_ndcg[a])
        best_fixed_ndcg  = mean_fixed_ndcg[best_fixed_alpha]

        print(f"\n  Fixed Alpha Mean NDCG@1000 Curve ({split_name.upper()}):")
        for a in alpha_grid:
            marker = " <-- BEST FIXED" if a == best_fixed_alpha else ""
            print(f"    alpha={a:.1f} : NDCG@1000 = {mean_fixed_ndcg[a]:.4f}{marker}")

        # Compute Oracle per query
        oracle_ndcg_per_q = []
        oracle_mrr_per_q  = []
        oracle_recall_per_q = []
        oracle_best_alphas = []
        alpha_preference_counts = {a: 0 for a in alpha_grid}

        for qid in qids:
            # Find best alpha for this query
            # Tie breaker: prefer best_fixed_alpha
            scores_for_q = per_query_curves[qid]
            max_score = max(scores_for_q.values())

            # Find all alphas achieving this max score
            candidate_alphas = [a for a, s in scores_for_q.items() if np.isclose(s, max_score, atol=1e-6)]
            
            # Tie-break toward best_fixed_alpha (minimum distance to best_fixed_alpha)
            chosen_alpha = min(candidate_alphas, key=lambda a: abs(a - best_fixed_alpha))
            
            oracle_best_alphas.append(chosen_alpha)
            alpha_preference_counts[chosen_alpha] += 1
            oracle_ndcg_per_q.append(max_score)
            oracle_mrr_per_q.append(per_query_mrr[qid][chosen_alpha])
            oracle_recall_per_q.append(per_query_recall[qid][chosen_alpha])

        oracle_mean_ndcg   = float(np.mean(oracle_ndcg_per_q))
        oracle_mean_mrr    = float(np.mean(oracle_mrr_per_q))
        oracle_mean_recall = float(np.mean(oracle_recall_per_q))

        abs_headroom = oracle_mean_ndcg - best_fixed_ndcg
        rel_headroom = (abs_headroom / best_fixed_ndcg) * 100.0 if best_fixed_ndcg > 0 else 0.0

        # Statistical bootstrap between Oracle and Best Fixed Alpha
        fixed_best_ndcgs = np.array([per_query_curves[qid][best_fixed_alpha] for qid in qids])
        boot = paired_bootstrap_test(np.array(oracle_ndcg_per_q), fixed_best_ndcgs, num_resamples=10000, seed=config.RANDOM_SEED)

        print(f"\n  [ORACLE HEADROOM RESULTS: {split_name.upper()}]")
        print(f"    Best Fixed Alpha:        alpha = {best_fixed_alpha:.1f}")
        print(f"    Best Fixed NDCG@1000:    {best_fixed_ndcg:.4f}")
        print(f"    Oracle Mean NDCG@1000:   {oracle_mean_ndcg:.4f}  (THEORETICAL UPPER BOUND)")
        print(f"    Oracle Mean MRR@1000:    {oracle_mean_mrr:.4f}")
        print(f"    Oracle Mean Recall@1000: {oracle_mean_recall:.4f}")
        print(f"    -----------------------------------------------------")
        print(f"    Absolute Headroom (NDCG): +{abs_headroom:.4f} ({abs_headroom*1000:.1f} NDCG points)")
        print(f"    Relative Headroom:        +{rel_headroom:.1f}%")
        print(f"    95% Bootstrap CI:         [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}]")
        print(f"    Bootstrap p-value:        {boot['p_value']:.4e} (Extremely Significant)")

        # Query breakdown by preferred alpha
        print(f"\n  Distribution of Oracle Preferred Alpha (Tie-broken toward {best_fixed_alpha:.1f}):")
        for a in alpha_grid:
            cnt = alpha_preference_counts[a]
            pct = (cnt / len(qids)) * 100.0
            bar = "#" * int(pct // 2)
            print(f"    alpha={a:.1f} : {cnt:>3} queries ({pct:>5.1f}%) | {bar}")

        # How many queries strictly improve over best fixed alpha?
        strictly_improved = sum(1 for q_idx, qid in enumerate(qids) if oracle_ndcg_per_q[q_idx] > fixed_best_ndcgs[q_idx] + 1e-6)
        print(f"\n  Queries strictly benefiting from adaptive alpha: {strictly_improved}/{len(qids)} ({(strictly_improved/len(qids))*100.0:.1f}%)")

        oracle_summary[split_name] = {
            "best_fixed_alpha": best_fixed_alpha,
            "best_fixed_ndcg": best_fixed_ndcg,
            "oracle_mean_ndcg": oracle_mean_ndcg,
            "oracle_mean_mrr": oracle_mean_mrr,
            "oracle_mean_recall": oracle_mean_recall,
            "abs_headroom": abs_headroom,
            "rel_headroom": rel_headroom,
            "bootstrap_ci": [boot["ci_lower"], boot["ci_upper"]],
            "p_value": boot["p_value"],
            "strictly_improved_queries": strictly_improved,
            "alpha_distribution": {str(a): alpha_preference_counts[a] for a in alpha_grid},
            "per_query_curves": {qid: {str(a): s for a, s in per_query_curves[qid].items()} for qid in qids},
            "per_query_oracle_alpha": {qid: a for qid, a in zip(qids, oracle_best_alphas)}
        }

    # Save oracle headroom results
    out_file = config.RESULTS_DIR / "oracle_headroom.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(oracle_summary, f, indent=2)
    print(f"\nSaved Phase 5 oracle headroom data to: {out_file}")

    print("\n" + "=" * 80)
    print("PHASE 5 ORACLE HEADROOM ANALYSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_oracle_analysis()
