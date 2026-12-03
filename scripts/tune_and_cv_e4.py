import json
import pickle
import sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluator import evaluate_run, load_qrels
from fusion.rrf_fusion import tune_fixed_rrf_on_dev, weighted_rrf_fusion

def main():
    runs_dir = PROJECT_ROOT / "runs"
    qrels_tr = load_qrels(PROJECT_ROOT / "data" / "train" / "qrel.txt")
    qrels_dev = load_qrels(PROJECT_ROOT / "data" / "dev" / "qrel.txt")

    with open(runs_dir / "bm25_train.pkl", "rb") as f:
        b_tr = pickle.load(f)
    with open(runs_dir / "bge_m3_train.pkl", "rb") as f:
        d_tr = pickle.load(f)

    with open(runs_dir / "bm25_dev.pkl", "rb") as f:
        b_dev = pickle.load(f)
    with open(runs_dir / "bge_m3_dev.pkl", "rb") as f:
        d_dev = pickle.load(f)

    print("=" * 80)
    print("E4 FUSION PARAMETER TUNING & CROSS-VALIDATION")
    print("=" * 80)

    # 1. Tune purely on Train
    k_tr, a_tr, ndcg_tr = tune_fixed_rrf_on_dev(b_tr, d_tr, qrels_tr)
    print(f"\n1. Train-Tuned Parameters: k*={k_tr}, alpha*={a_tr} (Train NDCG@1000 = {ndcg_tr:.4f})")

    # Evaluate Train-tuned parameters on Dev
    run_dev_from_tr = weighted_rrf_fusion(b_dev, d_dev, k=k_tr, alpha=a_tr)
    m_dev_tr, _, _ = evaluate_run(run_dev_from_tr, qrels_dev)
    print(f"   Dev Performance using Train-Tuned (k={k_tr}, alpha={a_tr}):")
    print(f"   NDCG@1000 = {m_dev_tr['ndcg@1000']:.4f} | MRR = {m_dev_tr['mrr@1000']:.4f} | R@1000 = {m_dev_tr['recall@1000']:.4f}")

    # 2. Tune purely on Dev
    k_dev, a_dev, ndcg_dev = tune_fixed_rrf_on_dev(b_dev, d_dev, qrels_dev)
    print(f"\n2. Dev-Tuned Parameters: k*={k_dev}, alpha*={a_dev} (Dev NDCG@1000 = {ndcg_dev:.4f})")

    diff = m_dev_tr['ndcg@1000'] - ndcg_dev
    print(f"   Difference (Train-tuned on Dev vs. Dev-tuned on Dev): {diff:+.4f}")

    # 3. 5-Fold Cross-Validation over Train + Dev (300 queries)
    print("\n3. 5-Fold Cross-Validation over Train + Dev (300 queries):")
    # Merge train and dev runs
    b_all = {**b_tr, **b_dev}
    d_all = {**d_tr, **d_dev}
    qrels_all = {**qrels_tr, **qrels_dev}
    all_qids = sorted(qrels_all.keys(), key=lambda x: int(x) if x.isdigit() else x)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_fused = {}
    fold_params = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_qids), 1):
        tr_qids = [all_qids[i] for i in train_idx]
        val_qids = [all_qids[i] for i in val_idx]

        b_fold_tr = {q: b_all[q] for q in tr_qids if q in b_all}
        d_fold_tr = {q: d_all[q] for q in tr_qids if q in d_all}
        qrels_fold_tr = {q: qrels_all[q] for q in tr_qids if q in qrels_all}

        # Grid search on fold train
        best_k, best_a, _ = tune_fixed_rrf_on_dev(b_fold_tr, d_fold_tr, qrels_fold_tr)
        fold_params.append((best_k, best_a))

        # Evaluate on fold val
        b_fold_val = {q: b_all[q] for q in val_qids if q in b_all}
        d_fold_val = {q: d_all[q] for q in val_qids if q in d_all}
        val_fused = weighted_rrf_fusion(b_fold_val, d_fold_val, k=best_k, alpha=best_a)
        oof_fused.update(val_fused)

    m_cv, _, _ = evaluate_run(oof_fused, qrels_all)
    print(f"   Per-fold tuned (k, alpha): {fold_params}")
    print(f"   5-Fold CV OOF NDCG@1000 = {m_cv['ndcg@1000']:.4f}")
    print(f"   5-Fold CV OOF MRR@1000  = {m_cv['mrr@1000']:.4f}")
    print(f"   5-Fold CV OOF Recall@1000 = {m_cv['recall@1000']:.4f}")

if __name__ == "__main__":
    main()

