"""
Compares old fusion baselines (BM25 + MiniLM linear score fusion and RRF) against
the upgraded BGE-M3 passage fusion (E4) on the DEV split with paired bootstrap significance testing.
"""
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluator import evaluate_run, load_qrels, paired_bootstrap_test
from fusion.rrf_fusion import tune_fixed_rrf_on_dev, weighted_rrf_fusion

def main():
    qrels = load_qrels(PROJECT_ROOT / "data" / "dev" / "qrel.txt")
    runs_dir = PROJECT_ROOT / "runs"

    with open(runs_dir / "bm25_dev.pkl", "rb") as f:
        bm25_dev = pickle.load(f)
    with open(runs_dir / "dense_dev.pkl", "rb") as f:
        minilm_dev = pickle.load(f)
    with open(runs_dir / "fusion_e4_dev.pkl", "rb") as f:
        e4 = pickle.load(f)

    # 1. Old linear fusion
    with open(runs_dir / "fusion_linear_dev.pkl", "rb") as f:
        old_linear = pickle.load(f)
    m_lin, p_lin, _ = evaluate_run(old_linear, qrels)

    # 2. Old RRF tuned the exact same way on DEV
    best_k, best_a, _ = tune_fixed_rrf_on_dev(bm25_dev, minilm_dev, qrels)
    old_rrf = weighted_rrf_fusion(bm25_dev, minilm_dev, k=best_k, alpha=best_a)
    m_rrf, p_rrf, _ = evaluate_run(old_rrf, qrels)

    m4, p4, _ = evaluate_run(e4, qrels)

    print("--- REFERENCE OLD FUSION (BM25 + MiniLM) vs NEW E4 (BM25 + BGE-M3) ON DEV ---")
    print(f"{'System':<35} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'Recall@10':<10} | {'Recall@100':<10} | {'Recall@1000':<12}")
    print("-" * 95)
    print(f"{'Old Best Linear (BM25 + MiniLM)':<35} | {m_lin['ndcg@1000']:<10.4f} | {m_lin['mrr@1000']:<10.4f} | {m_lin.get('recall@10', 0.0):<10.4f} | {m_lin['recall@100']:<10.4f} | {m_lin['recall@1000']:<12.4f}")
    print(f"{f'Old Best RRF (k={best_k}, a={best_a})':<35} | {m_rrf['ndcg@1000']:<10.4f} | {m_rrf['mrr@1000']:<10.4f} | {m_rrf.get('recall@10', 0.0):<10.4f} | {m_rrf['recall@100']:<10.4f} | {m_rrf['recall@1000']:<12.4f}")
    print(f"{'New E4 (BM25 + BGE-M3 RRF)':<35} | {m4['ndcg@1000']:<10.4f} | {m4['mrr@1000']:<10.4f} | {m4.get('recall@10', 0.0):<10.4f} | {m4['recall@100']:<10.4f} | {m4['recall@1000']:<12.4f}")

    print("\n--- PAIRED BOOTSTRAP SIGNIFICANCE (10,000 resamples) ---")
    res_e4_vs_lin = paired_bootstrap_test(p4['ndcg@1000'], p_lin['ndcg@1000'], num_resamples=10000, seed=42)
    res_e4_vs_rrf = paired_bootstrap_test(p4['ndcg@1000'], p_rrf['ndcg@1000'], num_resamples=10000, seed=42)

    print(f"E4 vs Old Linear: delta = {res_e4_vs_lin['mean_diff']:+.4f}, 95% CI: [{res_e4_vs_lin['ci_lower']:+.4f}, {res_e4_vs_lin['ci_upper']:+.4f}], p = {res_e4_vs_lin['p_value']:.4f}")
    print(f"E4 vs Old RRF:    delta = {res_e4_vs_rrf['mean_diff']:+.4f}, 95% CI: [{res_e4_vs_rrf['ci_lower']:+.4f}, {res_e4_vs_rrf['ci_upper']:+.4f}], p = {res_e4_vs_rrf['p_value']:.4f}")

if __name__ == "__main__":
    main()

