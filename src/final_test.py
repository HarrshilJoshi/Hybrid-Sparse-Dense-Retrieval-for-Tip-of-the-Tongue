"""
Phase 8: Final Test Set Evaluation.
Evaluates all finalized configurations ONCE on the official TEST split (150 queries)
using test qrels (data/test_qrels.txt).

Systems evaluated:
  - Official BM25 Baseline (reference)
  - Official DistilBERT Baseline (reference)
  - E1: BM25 Baseline (Pyserini, k1=0.8, b=1.0)
  - E2: Dense Baseline (all-MiniLM-L6-v2, max_seq=256)
  - E3: Linear Score Fusion (alpha* = 0.6)
  - E4: Plain RRF (k* = 10, alpha = 0.5)
  - E5: Round-Robin Merge
  - E7: Rule-Based Adaptive Weighting (Dev-tuned rules)
  - E8: Learned Adaptive Weighting (DecisionTree depth=3 trained on Train+Dev)
  - E8 (Ablation): Learned with sentence annotations

Computes paired bootstrap 95% CIs and p-values vs best fixed baseline.
Exports final results to CSV and JSON.
"""
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import compute_single_query_metrics, evaluate_run, load_qrels, paired_bootstrap_test, write_trec_run
from src.features import build_feature_dict
from src.fusion import linear_score_fusion, rrf_fusion, round_robin_merge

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
    fused_run = {}
    for qid, alpha_q in query_alphas.items():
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

def run_final_test_evaluation():
    print("=" * 80)
    print("PHASE 8: FINAL TEST EVALUATION (OFFICIAL TEST SPLIT - 150 QUERIES)")
    print(f"Test Qrels: {config.TEST_QRELS}")
    print("=" * 80)

    # 1. Load test data and existing test runs
    test_qrels = load_qrels(config.TEST_QRELS)
    test_queries = load_queries_jsonl(config.TEST_JSONL)
    test_qids = sorted(test_qrels.keys(), key=lambda x: int(x))
    print(f"Loaded {len(test_qids)} test queries and qrels.")

    bm25_test  = load_run_pkl(config.RUNS_DIR / "bm25_test.pkl")
    dense_test = load_run_pkl(config.RUNS_DIR / "dense_test.pkl")

    # Load Train+Dev data for training E8 model
    bm25_train = load_run_pkl(config.RUNS_DIR / "bm25_train.pkl")
    bm25_dev   = load_run_pkl(config.RUNS_DIR / "bm25_dev.pkl")
    dense_train = load_run_pkl(config.RUNS_DIR / "dense_train.pkl")
    dense_dev   = load_run_pkl(config.RUNS_DIR / "dense_dev.pkl")

    queries_train = load_queries_jsonl(config.TRAIN_JSONL)
    queries_dev   = load_queries_jsonl(config.DEV_JSONL)
    qrels_train   = load_qrels(config.TRAIN_QRELS)
    qrels_dev     = load_qrels(config.DEV_QRELS)

    with open(config.RESULTS_DIR / "oracle_headroom.json", "r", encoding="utf-8") as f:
        oracle_data = json.load(f)

    # 2. Build Test Fusion Runs (E3, E4, E5)
    print("\n[FUSION] Generating E3, E4, E5 Test Runs...")
    # E3: Linear Score Fusion (alpha* = 0.6)
    e3_test = linear_score_fusion(bm25_test, dense_test, alpha=0.6)
    write_trec_run(e3_test, config.RUNS_DIR / "fusion_linear_test.run", run_name="fusion_linear_alpha0.6")
    with open(config.RUNS_DIR / "fusion_linear_test.pkl", "wb") as f:
        pickle.dump(e3_test, f)

    # E4: Plain RRF (k* = 10, alpha = 0.5)
    e4_test = rrf_fusion(bm25_test, dense_test, k=10, alpha=0.5)
    write_trec_run(e4_test, config.RUNS_DIR / "fusion_rrf_test.run", run_name="fusion_rrf_k10")
    with open(config.RUNS_DIR / "fusion_rrf_test.pkl", "wb") as f:
        pickle.dump(e4_test, f)

    # E5: Round-Robin Merge
    e5_test = round_robin_merge(bm25_test, dense_test)
    write_trec_run(e5_test, config.RUNS_DIR / "fusion_roundrobin_test.run", run_name="fusion_roundrobin")
    with open(config.RUNS_DIR / "fusion_roundrobin_test.pkl", "wb") as f:
        pickle.dump(e5_test, f)

    # 3. Build E7 Rule-Based Test Run
    print("\n[ADAPTIVE E7] Applying Dev-tuned heuristic rules to Test queries...")
    with open(config.RESULTS_DIR / "adaptive_metrics.json", "r", encoding="utf-8") as f:
        adaptive_cfg = json.load(f)["e7_rule_based"]["best_params"]

    print(f"  Using rule parameters: {adaptive_cfg}")
    test_features = {}
    for qid in test_qids:
        q_obj = test_queries[qid]
        b_list = bm25_test.get(qid, [])
        d_list = dense_test.get(qid, [])
        test_features[qid] = build_feature_dict(q_obj, b_list, d_list, include_annotations=True)

    e7_test_alphas = {}
    for qid, feats in test_features.items():
        if feats["bm25_gap"] >= adaptive_cfg["bm25_gap_thresh"] and feats["hedge_count"] == 0:
            e7_test_alphas[qid] = adaptive_cfg["alpha_high"]
        elif feats["hedge_count"] >= adaptive_cfg["hedge_thresh"] and feats["bm25_gap"] < 1.0:
            e7_test_alphas[qid] = adaptive_cfg["alpha_low"]
        else:
            e7_test_alphas[qid] = adaptive_cfg["default_alpha"]

    e7_test = execute_per_query_weighted_rrf(bm25_test, dense_test, e7_test_alphas, k=10)
    write_trec_run(e7_test, config.RUNS_DIR / "adaptive_e7_test.run", run_name="adaptive_e7_rule")
    with open(config.RUNS_DIR / "adaptive_e7_test.pkl", "wb") as f:
        pickle.dump(e7_test, f)

    # 4. Train and Predict E8 Learned Model on Full Train+Dev (300 Queries)
    print("\n[ADAPTIVE E8] Training DecisionTreeRegressor(max_depth=3) on Train+Dev...")
    feature_cols = [
        "word_count", "hedge_count", "hedge_density", "negation_present",
        "bm25_top1_score", "bm25_gap", "dense_top1_score", "dense_gap",
        "top20_jaccard", "top1_agree"
    ]
    annotation_cols = [
        "ann_hedge_ratio", "ann_negation_ratio", "ann_plot_ratio", "ann_scene_ratio"
    ]

    # Build Training Matrix from Train (150) + Dev (150)
    X_train_list = []
    X_train_abl_list = []
    y_train_list = []

    for split_tag, q_dict, qrels, b_run, d_run, oracle_alphas in [
        ("train", queries_train, qrels_train, bm25_train, dense_train, oracle_data["train"]["per_query_oracle_alpha"]),
        ("dev",   queries_dev,   qrels_dev,   bm25_dev,   dense_dev,   oracle_data["dev"]["per_query_oracle_alpha"]),
    ]:
        for qid in sorted(qrels.keys(), key=lambda x: int(x)):
            q_obj = q_dict[qid]
            gold_id = qrels[qid]
            b_list = b_run.get(qid, [])
            d_list = d_run.get(qid, [])
            f_dict = build_feature_dict(q_obj, b_list, d_list, include_annotations=True)

            b_docs = set([d for d, _ in b_list])
            d_docs = set([d for d, _ in d_list])
            # Only train on queries where gold is retrievable in at least one list
            if (gold_id in b_docs) or (gold_id in d_docs):
                X_train_list.append([f_dict[col] for col in feature_cols])
                X_train_abl_list.append([f_dict[col] for col in feature_cols + annotation_cols])
                y_train_list.append(oracle_alphas[qid])

    X_tr = np.array(X_train_list, dtype=np.float32)
    X_tr_abl = np.array(X_train_abl_list, dtype=np.float32)
    y_tr = np.array(y_train_list, dtype=np.float32)
    print(f"  Trained on {len(X_tr)} retrievable queries from Train+Dev.")

    # Train Main Model (Text features only)
    model_e8 = DecisionTreeRegressor(max_depth=3, random_state=config.RANDOM_SEED)
    model_e8.fit(X_tr, y_tr)

    # Train Ablation Model
    model_e8_abl = DecisionTreeRegressor(max_depth=3, random_state=config.RANDOM_SEED)
    model_e8_abl.fit(X_tr_abl, y_tr)

    # Predict Test Alphas
    X_test = np.array([[test_features[qid][col] for col in feature_cols] for qid in test_qids], dtype=np.float32)
    X_test_abl = np.array([[test_features[qid][col] for col in feature_cols + annotation_cols] for qid in test_qids], dtype=np.float32)

    e8_preds = np.clip(model_e8.predict(X_test), 0.0, 1.0)
    e8_abl_preds = np.clip(model_e8_abl.predict(X_test_abl), 0.0, 1.0)

    e8_test_alphas = {qid: float(pred) for qid, pred in zip(test_qids, e8_preds)}
    e8_abl_test_alphas = {qid: float(pred) for qid, pred in zip(test_qids, e8_abl_preds)}

    e8_test = execute_per_query_weighted_rrf(bm25_test, dense_test, e8_test_alphas, k=10)
    write_trec_run(e8_test, config.RUNS_DIR / "adaptive_e8_test.run", run_name="adaptive_e8_learned")
    with open(config.RUNS_DIR / "adaptive_e8_test.pkl", "wb") as f:
        pickle.dump(e8_test, f)

    e8_abl_test = execute_per_query_weighted_rrf(bm25_test, dense_test, e8_abl_test_alphas, k=10)
    write_trec_run(e8_abl_test, config.RUNS_DIR / "adaptive_e8_ablation_test.run", run_name="adaptive_e8_ablation")

    # 5. Evaluate All Systems on Test Qrels
    print("\n" + "=" * 95)
    print("EVALUATING ALL CONFIGURATIONS ON OFFICIAL TEST QRELS")
    print("=" * 95)

    test_systems = {
        "Official BM25 (TREC Baseline)": config.OFFICIAL_RUNS_DIR / "bm25_test.run",
        "Official DistilBERT (TREC Baseline)": config.OFFICIAL_RUNS_DIR / "distilbert_test.run",
        "E1: BM25 (Pyserini, k1=0.8, b=1.0)": bm25_test,
        "E2: Dense (all-MiniLM-L6-v2)": dense_test,
        "E3: Linear Score Fusion (alpha=0.6)": e3_test,
        "E4: Plain RRF (k=10, alpha=0.5)": e4_test,
        "E5: Round-Robin Merge": e5_test,
        "E7: Rule-Based Adaptive Weighting": e7_test,
        "E8: Learned Adaptive Weighting": e8_test,
        "E8: Learned (Gold Ann. Ablation)": e8_abl_test,
    }

    test_results = {}
    per_q_test_ndcg = {}

    for sys_name, run_obj in test_systems.items():
        means, per_q, _ = evaluate_run(run_obj, test_qrels)
        test_results[sys_name] = means
        per_q_test_ndcg[sys_name] = per_q["ndcg@1000"]

    # Choose primary reference baseline for bootstrap testing: Best Fixed Baseline on Dev (E5 or E3)
    ref_baseline = "E3: Linear Score Fusion (alpha=0.6)"
    ref_ndcg_array = per_q_test_ndcg[ref_baseline]
    bm25_ref_array = per_q_test_ndcg["E1: BM25 (Pyserini, k1=0.8, b=1.0)"]

    print(f"\n{'System':<36} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'Recall@1000':<11} | {'Recall@100':<10} | {'Success@10':<10}")
    print("-" * 96)
    for sys_name, m in test_results.items():
        print(f"{sys_name:<36} | {m['ndcg@1000']:<10.4f} | {m['mrr@1000']:<10.4f} | {m['recall@1000']:<11.4f} | {m['recall@100']:<10.4f} | {m['success@10']:<10.4f}")

    # Bootstrap hypothesis testing vs. Best Fixed Baseline & vs. BM25
    print("\n" + "=" * 95)
    print("PAIRED BOOTSTRAP HYPOTHESIS TESTS ON TEST SPLIT (10,000 RESAMPLES)")
    print("=" * 95)

    bootstrap_vs_fixed = {}
    bootstrap_vs_bm25 = {}

    print("\n--- A. Significance vs. Best Fixed Hybrid (E3 Linear Fusion alpha=0.6) ---")
    for sys_name in test_systems:
        if sys_name == ref_baseline:
            continue
        boot = paired_bootstrap_test(per_q_test_ndcg[sys_name], ref_ndcg_array, num_resamples=10000, seed=config.RANDOM_SEED)
        bootstrap_vs_fixed[sys_name] = boot
        sig_star = "***" if boot["p_value"] < 0.001 else "**" if boot["p_value"] < 0.01 else "*" if boot["p_value"] < 0.05 else "ns"
        print(f"  {sys_name:<36} vs E3: Diff={boot['mean_diff']:+.4f} | 95% CI: [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}] | p={boot['p_value']:.4f} ({sig_star})")

    print("\n--- B. Significance vs. Sparse BM25 Baseline (E1) ---")
    for sys_name in test_systems:
        if sys_name in ["Official BM25 (TREC Baseline)", "Official DistilBERT (TREC Baseline)", "E1: BM25 (Pyserini, k1=0.8, b=1.0)"]:
            continue
        boot = paired_bootstrap_test(per_q_test_ndcg[sys_name], bm25_ref_array, num_resamples=10000, seed=config.RANDOM_SEED)
        bootstrap_vs_bm25[sys_name] = boot
        sig_star = "***" if boot["p_value"] < 0.001 else "**" if boot["p_value"] < 0.01 else "*" if boot["p_value"] < 0.05 else "ns"
        print(f"  {sys_name:<36} vs BM25: Diff={boot['mean_diff']:+.4f} | 95% CI: [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}] | p={boot['p_value']:.4f} ({sig_star})")

    # 6. Export Results to CSV and JSON
    csv_file = config.RESULTS_DIR / "final_test_results.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["System", "NDCG@1000", "MRR@1000", "Recall@1000", "Recall@100", "Success@10", "Diff_vs_Fixed", "CI_Fixed_Lower", "CI_Fixed_Upper", "P_Val_Fixed", "Diff_vs_BM25", "P_Val_BM25"])
        for sys_name, m in test_results.items():
            b_fix = bootstrap_vs_fixed.get(sys_name, {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "p_value": 1.0})
            b_bm25 = bootstrap_vs_bm25.get(sys_name, {"mean_diff": 0.0, "p_value": 1.0})
            writer.writerow([
                sys_name,
                f"{m['ndcg@1000']:.4f}",
                f"{m['mrr@1000']:.4f}",
                f"{m['recall@1000']:.4f}",
                f"{m['recall@100']:.4f}",
                f"{m['success@10']:.4f}",
                f"{b_fix['mean_diff']:+.4f}",
                f"{b_fix['ci_lower']:+.4f}",
                f"{b_fix['ci_upper']:+.4f}",
                f"{b_fix['p_value']:.4f}",
                f"{b_bm25['mean_diff']:+.4f}",
                f"{b_bm25['p_value']:.4f}",
            ])
    print(f"\nSaved CSV final test results to: {csv_file}")

    json_file = config.RESULTS_DIR / "final_test_results.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({
            "metrics": test_results,
            "bootstrap_vs_fixed": bootstrap_vs_fixed,
            "bootstrap_vs_bm25": bootstrap_vs_bm25
        }, f, indent=2)
    print(f"Saved JSON final test results to: {json_file}")

    print("\n" + "=" * 80)
    print("PHASE 8 FINAL TEST RUN COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_final_test_evaluation()
