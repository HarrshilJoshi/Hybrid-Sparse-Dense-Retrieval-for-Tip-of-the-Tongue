"""
Computes official Step 3 Dev metrics for E1 (BM25), E2 (MiniLM), E3 (BGE-M3 MAX pooling),
E3 ablation (Mean-of-Top-2 pooling), and E4 (Fixed Fusion), along with paired bootstrap p-values.
"""
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluator import evaluate_run, load_qrels, paired_bootstrap_test

def main():
    qrels = load_qrels(Path('data/dev/qrel.txt'))
    runs_dir = Path('runs')

    with open(runs_dir / 'bm25_dev.pkl', 'rb') as f:
        e1 = pickle.load(f)
    with open(runs_dir / 'dense_dev.pkl', 'rb') as f:
        e2 = pickle.load(f)
    with open(runs_dir / 'bge_m3_dev.pkl', 'rb') as f:
        e3 = pickle.load(f)
    with open(runs_dir / 'bge_m3_mean_top2_dev.pkl', 'rb') as f:
        e3_abl = pickle.load(f)
    with open(runs_dir / 'fusion_e4_dev.pkl', 'rb') as f:
        e4 = pickle.load(f)

    m1, p1, qids = evaluate_run(e1, qrels)
    m2, p2, _ = evaluate_run(e2, qrels)
    m3, p3, _ = evaluate_run(e3, qrels)
    m3_abl, p3_abl, _ = evaluate_run(e3_abl, qrels)
    m4, p4, _ = evaluate_run(e4, qrels)

    print('--- DEV METRICS SUMMARY ---')
    print(f"{'Experiment':<25} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'Recall@10':<10} | {'Recall@100':<10} | {'Recall@1000':<12}")
    print("-" * 85)
    for name, m in [('E1 BM25', m1), ('E2 MiniLM (Doc-level)', m2), ('E3 BGE-M3 (MAX Pooling)', m3), ('E3 Ablation (Mean-Top2)', m3_abl), ('E4 BM25+BGE-M3 Fixed', m4)]:
        print(f"{name:<25} | {m['ndcg@1000']:<10.4f} | {m['mrr@1000']:<10.4f} | {m.get('recall@10', 0.0):<10.4f} | {m['recall@100']:<10.4f} | {m['recall@1000']:<12.4f}")

    print('\n--- PAIRED BOOTSTRAP SIGNIFICANCE (10,000 resamples) ---')
    res_e3_vs_e1 = paired_bootstrap_test(p3['ndcg@1000'], p1['ndcg@1000'], num_resamples=10000, seed=42)
    res_e3_vs_e2 = paired_bootstrap_test(p3['ndcg@1000'], p2['ndcg@1000'], num_resamples=10000, seed=42)
    res_e4_vs_e1 = paired_bootstrap_test(p4['ndcg@1000'], p1['ndcg@1000'], num_resamples=10000, seed=42)
    res_e4_vs_e2 = paired_bootstrap_test(p4['ndcg@1000'], p2['ndcg@1000'], num_resamples=10000, seed=42)
    res_e4_vs_e3 = paired_bootstrap_test(p4['ndcg@1000'], p3['ndcg@1000'], num_resamples=10000, seed=42)
    res_e3_vs_e3abl = paired_bootstrap_test(p3['ndcg@1000'], p3_abl['ndcg@1000'], num_resamples=10000, seed=42)

    print(f"E3 vs E1 (BM25):     delta = {res_e3_vs_e1['mean_diff']:+.4f}, 95% CI: [{res_e3_vs_e1['ci_lower']:+.4f}, {res_e3_vs_e1['ci_upper']:+.4f}], p = {res_e3_vs_e1['p_value']:.4f}")
    print(f"E3 vs E2 (MiniLM):   delta = {res_e3_vs_e2['mean_diff']:+.4f}, 95% CI: [{res_e3_vs_e2['ci_lower']:+.4f}, {res_e3_vs_e2['ci_upper']:+.4f}], p = {res_e3_vs_e2['p_value']:.4f}")
    print(f"E4 vs E1 (BM25):     delta = {res_e4_vs_e1['mean_diff']:+.4f}, 95% CI: [{res_e4_vs_e1['ci_lower']:+.4f}, {res_e4_vs_e1['ci_upper']:+.4f}], p = {res_e4_vs_e1['p_value']:.4f}")
    print(f"E4 vs E2 (MiniLM):   delta = {res_e4_vs_e2['mean_diff']:+.4f}, 95% CI: [{res_e4_vs_e2['ci_lower']:+.4f}, {res_e4_vs_e2['ci_upper']:+.4f}], p = {res_e4_vs_e2['p_value']:.4f}")
    print(f"E4 vs E3 (BGE-M3):   delta = {res_e4_vs_e3['mean_diff']:+.4f}, 95% CI: [{res_e4_vs_e3['ci_lower']:+.4f}, {res_e4_vs_e3['ci_upper']:+.4f}], p = {res_e4_vs_e3['p_value']:.4f}")
    print(f"E3 MAX vs Mean-Top2: delta = {res_e3_vs_e3abl['mean_diff']:+.4f}, 95% CI: [{res_e3_vs_e3abl['ci_lower']:+.4f}, {res_e3_vs_e3abl['ci_upper']:+.4f}], p = {res_e3_vs_e3abl['p_value']:.4f}")

if __name__ == '__main__':
    main()
