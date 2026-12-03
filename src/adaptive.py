"""
Phase 6: Adaptive Weighting Experiments (E7 Rule-Based, E8 Learned 5-Fold CV).
Implements:
  - E7: Rule-based alpha(q) with thresholds tuned strictly on DEV.
  - E8: Learned alpha(q) via DecisionTreeRegressor(max_depth<=3) evaluated by
        5-fold cross-validation on Train+Dev combined (300 queries).
  - Ablation: 5-fold CV with gold sentence annotations added as features
        (clearly labeled as "annotation-based, not available in a real system").
"""
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import compute_single_query_metrics, evaluate_run, load_qrels, paired_bootstrap_test, write_trec_run
from src.features import build_feature_dict
from src.fusion import rrf_fusion

def load_run_pkl(pkl_path: Path) -> Dict[str, List[Tuple[str, float]]]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def load_queries_jsonl(jsonl_path: Path) -> Dict[str, Dict]:
    queries = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                queries[str(item["id"])] = item
    return queries

def execute_per_query_weighted_rrf(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    query_alphas: Dict[str, float],
    k: int = 10,
    max_k: int = config.TOP_K_RETRIEVAL
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Executes weighted RRF where each query q has its own alpha(q).
    score(d|q) = alpha(q) / (k + rank_BM25(d)) + (1 - alpha(q)) / (k + rank_dense(d))
    """
    fused_run = {}
    for qid in query_alphas:
        alpha_q = query_alphas[qid]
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

def tune_e7_rule_based_on_dev(dev_features: Dict[str, Dict], bm25_dev, dense_dev, qrels_dev):
    """
    Grid searches rule-based alpha thresholds on DEV to maximize NDCG@1000.
    """
    best_rule_ndcg = -1.0
    best_params = None
    default_alpha = 0.6  # Optimal fixed baseline

    # Grid parameters
    bm25_gap_thresholds = [1.5, 2.0, 2.5, 3.0]
    hedge_thresholds = [1, 2, 3]
    alpha_high_vals = [0.8, 0.9, 1.0]
    alpha_low_vals = [0.1, 0.2, 0.3]

    for bg_thresh in bm25_gap_thresholds:
        for h_thresh in hedge_thresholds:
            for a_high in alpha_high_vals:
                for a_low in alpha_low_vals:
                    q_alphas = {}
                    for qid, feats in dev_features.items():
                        # Rule heuristic:
                        # High BM25 gap & low hedging -> BM25 dominant
                        if feats["bm25_gap"] >= bg_thresh and feats["hedge_count"] == 0:
                            q_alphas[qid] = a_high
                        # High hedging & low BM25 gap -> Dense dominant
                        elif feats["hedge_count"] >= h_thresh and feats["bm25_gap"] < 1.0:
                            q_alphas[qid] = a_low
                        else:
                            q_alphas[qid] = default_alpha

                    run_fused = execute_per_query_weighted_rrf(bm25_dev, dense_dev, q_alphas, k=10)
                    means, _, _ = evaluate_run(run_fused, qrels_dev)
                    if means["ndcg@1000"] > best_rule_ndcg:
                        best_rule_ndcg = means["ndcg@1000"]
                        best_params = {
                            "bm25_gap_thresh": bg_thresh,
                            "hedge_thresh": h_thresh,
                            "alpha_high": a_high,
                            "alpha_low": a_low,
                            "default_alpha": default_alpha
                        }

    return best_params, best_rule_ndcg

def apply_rule(feats: Dict[str, float], params: Dict) -> float:
    if feats["bm25_gap"] >= params["bm25_gap_thresh"] and feats["hedge_count"] == 0:
        return params["alpha_high"]
    elif feats["hedge_count"] >= params["hedge_thresh"] and feats["bm25_gap"] < 1.0:
        return params["alpha_low"]
    else:
        return params["default_alpha"]

def run_adaptive_experiments():
    print("=" * 80)
    print("PHASE 6: ADAPTIVE WEIGHTING (E7 RULE-BASED, E8 LEARNED 5-FOLD CV)")
    print("=" * 80)

    # 1. Load data & runs
    bm25_train = load_run_pkl(config.RUNS_DIR / "bm25_train.pkl")
    bm25_dev   = load_run_pkl(config.RUNS_DIR / "bm25_dev.pkl")
    dense_train = load_run_pkl(config.RUNS_DIR / "dense_train.pkl")
    dense_dev   = load_run_pkl(config.RUNS_DIR / "dense_dev.pkl")

    queries_train = load_queries_jsonl(config.TRAIN_JSONL)
    queries_dev   = load_queries_jsonl(config.DEV_JSONL)

    qrels_train = load_qrels(config.TRAIN_QRELS)
    qrels_dev   = load_qrels(config.DEV_QRELS)

    # Load Oracle labels from Phase 5
    with open(config.RESULTS_DIR / "oracle_headroom.json", "r", encoding="utf-8") as f:
        oracle_data = json.load(f)

    oracle_train_alphas = oracle_data["train"]["per_query_oracle_alpha"]
    oracle_dev_alphas   = oracle_data["dev"]["per_query_oracle_alpha"]

    # 2. Extract Features (WITHOUT gold relevance)
    print("\n[FEATURES] Extracting text & retrieval features for Train and Dev...")
    features_train = {}
    for qid in sorted(queries_train.keys(), key=lambda x: int(x)):
        q_obj = queries_train[qid]
        b_list = bm25_train.get(qid, [])
        d_list = dense_train.get(qid, [])
        features_train[qid] = build_feature_dict(q_obj, b_list, d_list, include_annotations=True)

    features_dev = {}
    for qid in sorted(queries_dev.keys(), key=lambda x: int(x)):
        q_obj = queries_dev[qid]
        b_list = bm25_dev.get(qid, [])
        d_list = dense_dev.get(qid, [])
        features_dev[qid] = build_feature_dict(q_obj, b_list, d_list, include_annotations=True)

    print(f"Extracted {len(features_train)} feature vectors for Train, {len(features_dev)} for Dev.")

    # -------------------------------------------------------------
    # 3. E7: Rule-Based Adaptive Weighting
    # -------------------------------------------------------------
    print("\n--- 3. E7: Rule-Based Adaptive Weighting (Tuned on DEV) ---")
    best_rule_params, best_dev_rule_ndcg = tune_e7_rule_based_on_dev(
        features_dev, bm25_dev, dense_dev, qrels_dev
    )
    print(f"Optimal Dev Rule Parameters: {best_rule_params}")
    print(f"Dev NDCG@1000 under optimal rule: {best_dev_rule_ndcg:.4f}")

    # Apply rule to Dev
    e7_dev_alphas = {qid: apply_rule(features_dev[qid], best_rule_params) for qid in features_dev}
    e7_dev_run = execute_per_query_weighted_rrf(bm25_dev, dense_dev, e7_dev_alphas, k=10)
    e7_dev_means, e7_dev_per_q, _ = evaluate_run(e7_dev_run, qrels_dev)

    # Apply rule to Train
    e7_train_alphas = {qid: apply_rule(features_train[qid], best_rule_params) for qid in features_train}
    e7_train_run = execute_per_query_weighted_rrf(bm25_train, dense_train, e7_train_alphas, k=10)
    e7_train_means, e7_train_per_q, _ = evaluate_run(e7_train_run, qrels_train)

    write_trec_run(e7_train_run, config.RUNS_DIR / "adaptive_e7_train.run", run_name="e7_rule_based")
    write_trec_run(e7_dev_run,   config.RUNS_DIR / "adaptive_e7_dev.run",   run_name="e7_rule_based")

    print("\n[E7 RULE-BASED RESULTS]")
    print(f"  TRAIN Split: NDCG@1000 = {e7_train_means['ndcg@1000']:.4f} | MRR = {e7_train_means['mrr@1000']:.4f} | R@1000 = {e7_train_means['recall@1000']:.4f}")
    print(f"  DEV Split:   NDCG@1000 = {e7_dev_means['ndcg@1000']:.4f} | MRR = {e7_dev_means['mrr@1000']:.4f} | R@1000 = {e7_dev_means['recall@1000']:.4f}")

    # Bootstrap vs best fixed (E4 k=10, alpha=0.6)
    fixed_dev_run = rrf_fusion(bm25_dev, dense_dev, k=10, alpha=0.6)
    fixed_dev_means, fixed_dev_per_q, _ = evaluate_run(fixed_dev_run, qrels_dev)
    boot_e7 = paired_bootstrap_test(e7_dev_per_q["ndcg@1000"], fixed_dev_per_q["ndcg@1000"], seed=config.RANDOM_SEED)
    print(f"  Bootstrap on Dev (E7 vs Fixed alpha=0.6): Diff = {boot_e7['mean_diff']:+.4f}, p = {boot_e7['p_value']:.4f}")

    # -------------------------------------------------------------
    # 4. E8: Learned Adaptive Weighting (5-Fold CV on Train+Dev)
    # -------------------------------------------------------------
    print("\n--- 4. E8: Learned Adaptive Weighting (5-Fold CV on 300 Queries) ---")

    # Combine queries: 150 train + 150 dev = 300 queries
    combined_qids = [("train", qid) for qid in sorted(queries_train.keys(), key=lambda x: int(x))] + \
                    [("dev",   qid) for qid in sorted(queries_dev.keys(),   key=lambda x: int(x))]

    # Feature column names (Text + Retrieval features ONLY)
    feature_cols = [
        "word_count", "hedge_count", "hedge_density", "negation_present",
        "bm25_top1_score", "bm25_gap", "dense_top1_score", "dense_gap",
        "top20_jaccard", "top1_agree"
    ]
    annotation_cols = [
        "ann_hedge_ratio", "ann_negation_ratio", "ann_plot_ratio", "ann_scene_ratio"
    ]

    # Build design matrices
    X_list = []
    X_ablation_list = []
    y_list = []
    gold_in_pool_flags = []
    qrel_lookup = {}

    for split_tag, qid in combined_qids:
        if split_tag == "train":
            f_dict = features_train[qid]
            gold_id = qrels_train[qid]
            b_run = bm25_train
            d_run = dense_train
            oracle_a = oracle_train_alphas[qid]
        else:
            f_dict = features_dev[qid]
            gold_id = qrels_dev[qid]
            b_run = bm25_dev
            d_run = dense_dev
            oracle_a = oracle_dev_alphas[qid]

        qrel_lookup[(split_tag, qid)] = gold_id

        # Check if gold is in at least one list
        b_docs = set([d for d, _ in b_run.get(qid, [])])
        d_docs = set([d for d, _ in d_run.get(qid, [])])
        has_gold = (gold_id in b_docs) or (gold_id in d_docs)
        gold_in_pool_flags.append(has_gold)

        X_list.append([f_dict[col] for col in feature_cols])
        X_ablation_list.append([f_dict[col] for col in feature_cols + annotation_cols])
        y_list.append(oracle_a)

    X = np.array(X_list, dtype=np.float32)
    X_ablation = np.array(X_ablation_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    gold_in_pool = np.array(gold_in_pool_flags, dtype=bool)

    print(f"Total Combined Queries: {len(combined_qids)}")
    print(f"Queries with gold doc in at least one list: {gold_in_pool.sum()} / {len(gold_in_pool)} ({gold_in_pool.mean()*100:.1f}%)")
    print(f"Text feature dimensions: {X.shape[1]} | Ablation feature dimensions: {X_ablation.shape[1]}")

    # Set up 5-Fold Cross Validation
    kf = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    def evaluate_learned_model(X_data, model_desc: str):
        oof_predicted_alphas = np.zeros(len(combined_qids), dtype=np.float32)
        feature_importances = []

        fold_metrics = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_data), 1):
            # Restrict training strictly to queries whose gold doc is in at least one candidate list
            train_mask = train_idx[gold_in_pool[train_idx]]
            X_tr, y_tr = X_data[train_mask], y[train_mask]
            X_val = X_data[val_idx]

            # Small model: DecisionTreeRegressor(max_depth=3)
            model = DecisionTreeRegressor(max_depth=3, random_state=config.RANDOM_SEED)
            model.fit(X_tr, y_tr)

            preds = model.predict(X_val)
            preds_clipped = np.clip(preds, 0.0, 1.0)
            oof_predicted_alphas[val_idx] = preds_clipped
            feature_importances.append(model.feature_importances_)

        # Evaluate out-of-fold weighted RRF
        oof_ndcg_list = []
        oof_mrr_list = []
        oof_recall_list = []

        for idx, (split_tag, qid) in enumerate(combined_qids):
            alpha_pred = float(oof_predicted_alphas[idx])
            gold_id = qrel_lookup[(split_tag, qid)]
            b_run = bm25_train if split_tag == "train" else bm25_dev
            d_run = dense_train if split_tag == "train" else dense_dev

            # Execute single query weighted RRF
            b_list = b_run.get(qid, [])
            d_list = d_run.get(qid, [])
            b_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(b_list, 1)}
            d_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(d_list, 1)}
            all_docs = set(b_ranks.keys()) | set(d_ranks.keys())

            scored = []
            for doc_id in all_docs:
                s = 0.0
                if doc_id in b_ranks:
                    s += alpha_pred / (10 + b_ranks[doc_id])
                if doc_id in d_ranks:
                    s += (1.0 - alpha_pred) / (10 + d_ranks[doc_id])
                scored.append((doc_id, s))
            scored.sort(key=lambda x: x[1], reverse=True)
            top_retrieved = [doc_id for doc_id, _ in scored[:1000]]

            m = compute_single_query_metrics(top_retrieved, gold_id)
            oof_ndcg_list.append(m["ndcg@1000"])
            oof_mrr_list.append(m["mrr@1000"])
            oof_recall_list.append(m["recall@1000"])

        mean_ndcg = float(np.mean(oof_ndcg_list))
        mean_mrr = float(np.mean(oof_mrr_list))
        mean_recall = float(np.mean(oof_recall_list))
        mean_feat_imp = np.mean(feature_importances, axis=0)

        return {
            "mean_ndcg": mean_ndcg,
            "mean_mrr": mean_mrr,
            "mean_recall": mean_recall,
            "per_query_ndcg": np.array(oof_ndcg_list),
            "oof_alphas": oof_predicted_alphas,
            "feature_importances": mean_feat_imp
        }

    # Run Main E8 (Text-Only Features)
    res_e8_main = evaluate_learned_model(X, "E8 Learned (Text + Retrieval Features)")

    # Run Ablation E8 (With Gold Sentence Annotations)
    res_e8_ablation = evaluate_learned_model(X_ablation, "E8 Ablation (With Gold Annotations)")

    # Baseline: Fixed alpha=0.6 across all 300 queries
    fixed_300_ndcg = []
    for split_tag, qid in combined_qids:
        gold_id = qrel_lookup[(split_tag, qid)]
        b_run = bm25_train if split_tag == "train" else bm25_dev
        d_run = dense_train if split_tag == "train" else dense_dev
        f_run = rrf_fusion({qid: b_run.get(qid, [])}, {qid: d_run.get(qid, [])}, k=10, alpha=0.6)
        m = compute_single_query_metrics([d for d, _ in f_run[qid]], gold_id)
        fixed_300_ndcg.append(m["ndcg@1000"])
    fixed_300_ndcg = np.array(fixed_300_ndcg)
    mean_fixed_300 = float(np.mean(fixed_300_ndcg))

    # Statistical significance testing (CV vs Fixed alpha=0.6)
    boot_e8_main = paired_bootstrap_test(res_e8_main["per_query_ndcg"], fixed_300_ndcg, seed=config.RANDOM_SEED)
    boot_e8_abl  = paired_bootstrap_test(res_e8_ablation["per_query_ndcg"], fixed_300_ndcg, seed=config.RANDOM_SEED)

    print(f"\n[5-FOLD CV RESULTS (300 Train+Dev Queries)]")
    print(f"  Fixed Baseline (alpha=0.6):                  NDCG@1000 = {mean_fixed_300:.4f}")
    print(f"  E8 Learned (Text-only features):             NDCG@1000 = {res_e8_main['mean_ndcg']:.4f} | Diff: {boot_e8_main['mean_diff']:+.4f} (p={boot_e8_main['p_value']:.4f})")
    print(f"  E8 Ablation (with Gold Sentence Annotations): NDCG@1000 = {res_e8_ablation['mean_ndcg']:.4f} | Diff: {boot_e8_abl['mean_diff']:+.4f} (p={boot_e8_abl['p_value']:.4f})")
    print(f"    Recall@1000 (E8 Main):     {res_e8_main['mean_recall']:.4f}")
    print(f"    MRR@1000 (E8 Main):        {res_e8_main['mean_mrr']:.4f}")

    print("\n[E8 FEATURE IMPORTANCES (DecisionTreeRegressor max_depth=3)]")
    for feat_name, imp in sorted(zip(feature_cols, res_e8_main["feature_importances"]), key=lambda x: x[1], reverse=True):
        bar = "=" * int(imp * 40)
        print(f"  {feat_name:<20}: {imp:.4f} | {bar}")

    # Dev-split specific numbers for comparison in tables
    dev_mask = np.array([split_tag == "dev" for split_tag, _ in combined_qids])
    e8_dev_ndcg = float(np.mean(res_e8_main["per_query_ndcg"][dev_mask]))
    e8_dev_mrr = float(np.mean(np.array(res_e8_main["per_query_ndcg"])[dev_mask]))
    print(f"\n  E8 Dev-Subset NDCG@1000: {e8_dev_ndcg:.4f}")

    # Save summary metrics
    results_export = {
        "e7_rule_based": {
            "best_params": best_rule_params,
            "train_metrics": e7_train_means,
            "dev_metrics": e7_dev_means,
            "dev_bootstrap_vs_fixed": boot_e7
        },
        "e8_learned_5fold_cv": {
            "fixed_baseline_ndcg": mean_fixed_300,
            "e8_main_text_only": {
                "ndcg@1000": res_e8_main["mean_ndcg"],
                "mrr@1000": res_e8_main["mean_mrr"],
                "recall@1000": res_e8_main["mean_recall"],
                "bootstrap_vs_fixed": boot_e8_main,
                "feature_importances": {col: float(imp) for col, imp in zip(feature_cols, res_e8_main["feature_importances"])},
                "dev_subset_ndcg": e8_dev_ndcg
            },
            "e8_ablation_gold_annotations": {
                "ndcg@1000": res_e8_ablation["mean_ndcg"],
                "mrr@1000": res_e8_ablation["mean_mrr"],
                "recall@1000": res_e8_ablation["mean_recall"],
                "bootstrap_vs_fixed": boot_e8_abl
            }
        }
    }

    out_file = config.RESULTS_DIR / "adaptive_metrics.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_export, f, indent=2)
    print(f"\nSaved Phase 6 adaptive metrics to: {out_file}")

    print("\n" + "=" * 80)
    print("PHASE 6 ADAPTIVE WEIGHTING EXPERIMENTS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_adaptive_experiments()
