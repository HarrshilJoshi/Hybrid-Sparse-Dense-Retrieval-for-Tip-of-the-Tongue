"""
Step 8: Final Test Set Evaluation.
Evaluates all finalized systems ONCE on the official blind TEST split (150 queries)
against official relevance judgments (data/test_qrels.txt).

Systems evaluated:
  1. E1: BM25 (Pyserini, k1=0.8, b=1.0)
  2. E2: MiniLM (all-MiniLM-L6-v2 doc-level)
  3. E3: BGE-M3 (Passage-level, MAX pooling)
  4. E4: BM25 + BGE-M3 Fixed RRF (k=30, alpha=0.5, cross-validated on Train+Dev)
  5. Best Adaptive Fusion: Random Forest Combined (trained on Train+Dev)
  6. LTR-Standard: LambdaMART generic features (K=500, trained on Train+Dev)
  7. LTR-ToT: LambdaMART generic + ToT uncertainty features (K=500, trained on Train+Dev)

Computes:
  - NDCG@1000, MRR@1000, Recall@10, Recall@100, Recall@1000
  - 10,000 paired bootstrap tests vs E1 (BM25) and vs E4 (Fixed Fusion)
  - Failure analysis: Top-10 queries where E4 helps most vs BM25 and hurts most
  - Clean Markdown and CSV summary tables
"""

import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from eval.evaluator import (
    compute_single_query_metrics,
    evaluate_run,
    load_qrels,
    paired_bootstrap_test,
    write_trec_run,
)
from fusion.adaptive_fusion import AdaptiveFusionExperiment, extract_rich_query_features
from fusion.rrf_fusion import weighted_rrf_fusion
from ltr.dataset import LTRDatasetBuilder, STANDARD_FEATURE_NAMES, TOT_FEATURE_NAMES
from ltr.lambdamart import LambdaMARTRanker
from retrievers.bge_m3_retriever import BGEM3PassageRetriever
from retrievers.bm25_retriever import BM25Retriever
from retrievers.minilm_retriever import MiniLMRetriever


def load_queries_jsonl(jsonl_path: Path) -> List[Dict[str, Any]]:
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def main():
    cfg = get_config()
    runs_dir = PROJECT_ROOT / "runs"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STEP 8: FINAL TEST SET EVALUATION (150 BLIND QUERIES)")
    print("=" * 80)

    # 1. Load Queries and Ground-Truth Test Qrels
    test_queries = load_queries_jsonl(PROJECT_ROOT / "data" / "test" / "queries.jsonl")
    train_queries = load_queries_jsonl(PROJECT_ROOT / "data" / "train" / "queries.jsonl")
    dev_queries = load_queries_jsonl(PROJECT_ROOT / "data" / "dev" / "queries.jsonl")
    tr_dev_queries = train_queries + dev_queries

    qrels_test = load_qrels(PROJECT_ROOT / "data" / "test_qrels.txt")
    qrels_train = load_qrels(PROJECT_ROOT / "data" / "train" / "qrel.txt")
    qrels_dev = load_qrels(PROJECT_ROOT / "data" / "dev" / "qrel.txt")
    qrels_tr_dev = {**qrels_train, **qrels_dev}

    print(f"Loaded {len(test_queries)} Test queries and {len(qrels_test)} Test relevance labels.")

    # 2. Retrieve / Load E1 (BM25 Test)
    e1_pkl = runs_dir / "bm25_test.pkl"
    if e1_pkl.exists():
        print(f"[E1 BM25] Loading cached test run from {e1_pkl}...")
        with open(e1_pkl, "rb") as f:
            run_e1 = pickle.load(f)
    else:
        print("[E1 BM25] Running retrieval on test queries...")
        bm25_retriever = BM25Retriever()
        run_e1 = bm25_retriever.retrieve_batch(test_queries, top_k=1000)
        with open(e1_pkl, "wb") as f:
            pickle.dump(run_e1, f)
        write_trec_run(run_e1, runs_dir / "bm25_test.run", run_name="bm25_test")

    # 3. Retrieve / Load E2 (MiniLM Test)
    e2_pkl = runs_dir / "dense_test.pkl"
    if e2_pkl.exists():
        print(f"[E2 MiniLM] Loading cached test run from {e2_pkl}...")
        with open(e2_pkl, "rb") as f:
            run_e2 = pickle.load(f)
    else:
        print("[E2 MiniLM] Running retrieval on test queries...")
        minilm_retriever = MiniLMRetriever()
        run_e2 = minilm_retriever.retrieve_batch(test_queries, top_k=1000)
        with open(e2_pkl, "wb") as f:
            pickle.dump(run_e2, f)
        write_trec_run(run_e2, runs_dir / "dense_test.run", run_name="dense_test")

    # 4. Retrieve / Load E3 (BGE-M3 Passage Retrieval on Test)
    e3_pkl = runs_dir / "bge_m3_test.pkl"
    if e3_pkl.exists():
        print(f"[E3 BGE-M3] Loading cached test run from {e3_pkl}...")
        with open(e3_pkl, "rb") as f:
            run_e3 = pickle.load(f)
    else:
        print("[E3 BGE-M3] Running passage retrieval on test queries (FAISS Flat IP)...")
        t0 = time.time()
        bge_retriever = BGEM3PassageRetriever(aggregation="max")
        run_e3 = bge_retriever.retrieve_batch(
            test_queries,
            top_k=cfg["bge_m3"]["top_docs"],
            top_passages=cfg["bge_m3"]["top_passages"]
        )
        print(f"[E3 BGE-M3] Completed in {time.time()-t0:.1f}s.")
        with open(e3_pkl, "wb") as f:
            pickle.dump(run_e3, f)
        write_trec_run(run_e3, runs_dir / "bge_m3_test.run", run_name="bge_m3_test")

    # 5. E4: BM25 + BGE-M3 Fixed RRF (k=30, alpha=0.5)
    print("\n[E4 Fixed RRF] Computing hybrid fusion (k=30, alpha=0.5)...")
    run_e4 = weighted_rrf_fusion(run_e1, run_e3, alpha=0.5, k=30, max_k=1000)
    with open(runs_dir / "fusion_e4_test.pkl", "wb") as f:
        pickle.dump(run_e4, f)
    write_trec_run(run_e4, runs_dir / "fusion_e4_test.run", run_name="fusion_e4_test")

    # 6. Best Adaptive Fusion: Random Forest Combined
    print("\n[Adaptive Fusion] Training Random Forest on Train+Dev and scoring Test...")
    with open(runs_dir / "bm25_train.pkl", "rb") as f:
        bm25_tr = pickle.load(f)
    with open(runs_dir / "bm25_dev.pkl", "rb") as f:
        bm25_dev = pickle.load(f)
    bm25_tr_dev = {**bm25_tr, **bm25_dev}

    with open(runs_dir / "bge_m3_train.pkl", "rb") as f:
        bge_tr = pickle.load(f)
    with open(runs_dir / "bge_m3_dev.pkl", "rb") as f:
        bge_dev = pickle.load(f)
    bge_tr_dev = {**bge_tr, **bge_dev}

    # Extract features for Train+Dev queries
    tr_dev_feat_dict = {}
    oracle_alphas_tr_dev = {}
    for q_obj in tr_dev_queries:
        qid = str(q_obj["id"])
        if qid not in qrels_tr_dev:
            continue
        feats = extract_rich_query_features(q_obj, bm25_tr_dev.get(qid, []), bge_tr_dev.get(qid, []))
        tr_dev_feat_dict[qid] = feats

        # Compute oracle alpha for query
        gold_id = qrels_tr_dev[qid]
        best_alpha = 0.5
        best_recip = 0.0
        for alpha_cand in np.linspace(0.0, 1.0, 11):
            f_cand = weighted_rrf_fusion({qid: bm25_tr_dev.get(qid, [])}, {qid: bge_tr_dev.get(qid, [])}, alpha=alpha_cand, k=30, max_k=1000)
            ret = [d for d, _ in f_cand.get(qid, [])]
            rank = ret.index(gold_id) + 1 if gold_id in ret else 1001
            recip = 1.0 / rank if rank <= 1000 else 0.0
            if recip > best_recip:
                best_recip = recip
                best_alpha = alpha_cand
        oracle_alphas_tr_dev[qid] = best_alpha

    feat_cols = AdaptiveFusionExperiment.FEATURE_SETS["combined"]
    X_train_af = np.array([[tr_dev_feat_dict[qid][c] for c in feat_cols] for qid in tr_dev_feat_dict])
    y_train_af = np.array([oracle_alphas_tr_dev[qid] for qid in tr_dev_feat_dict])

    rf_model = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf_model.fit(X_train_af, y_train_af)

    # Predict alpha on Test queries
    test_feat_dict = {}
    for q_obj in test_queries:
        qid = str(q_obj["id"])
        feats = extract_rich_query_features(q_obj, run_e1.get(qid, []), run_e3.get(qid, []))
        test_feat_dict[qid] = feats

    X_test_af = np.array([[test_feat_dict[str(q["id"])][c] for c in feat_cols] for q in test_queries])
    pred_alphas_test = np.clip(rf_model.predict(X_test_af), 0.0, 1.0)

    run_adaptive: Dict[str, List[Tuple[str, float]]] = {}
    for i, q_obj in enumerate(test_queries):
        qid = str(q_obj["id"])
        alpha_q = float(pred_alphas_test[i])
        f_q = weighted_rrf_fusion({qid: run_e1.get(qid, [])}, {qid: run_e3.get(qid, [])}, alpha=alpha_q, k=30, max_k=1000)
        run_adaptive[qid] = f_q.get(qid, [])

    with open(runs_dir / "adaptive_rf_test.pkl", "wb") as f:
        pickle.dump(run_adaptive, f)
    write_trec_run(run_adaptive, runs_dir / "adaptive_rf_test.run", run_name="adaptive_rf_test")

    # 7. LambdaMART (LTR-Standard and LTR-ToT)
    ltr_std_pkl = runs_dir / "ltr_standard_test.pkl"
    ltr_tot_pkl = runs_dir / "ltr_tot_test.pkl"

    if ltr_std_pkl.exists() and ltr_tot_pkl.exists():
        print(f"[LTR] Loading precomputed test runs from {ltr_std_pkl.name} and {ltr_tot_pkl.name}...")
        with open(ltr_std_pkl, "rb") as f:
            run_ltr_std = pickle.load(f)
        with open(ltr_tot_pkl, "rb") as f:
            run_ltr_tot = pickle.load(f)
    else:
        print("\n[LambdaMART] Training LTR models on Train+Dev and scoring Test candidates (K=500)...")
        candidate_k = 500
        builder = LTRDatasetBuilder(candidate_k=candidate_k)

        # Gather all candidate doc IDs needed for Test
        test_cand_doc_ids = set()
        for qid in qrels_test:
            test_cand_doc_ids.update([d for d, _ in run_e1.get(qid, [])[:candidate_k]])
            test_cand_doc_ids.update([d for d, _ in run_e3.get(qid, [])[:candidate_k]])

        # Gather candidate doc IDs needed for Train+Dev
        tr_dev_cand_doc_ids = set()
        for qid in qrels_tr_dev:
            tr_dev_cand_doc_ids.update([d for d, _ in bm25_tr_dev.get(qid, [])[:candidate_k]])
            tr_dev_cand_doc_ids.update([d for d, _ in bge_tr_dev.get(qid, [])[:candidate_k]])

        all_cand_doc_ids = test_cand_doc_ids | tr_dev_cand_doc_ids
        print(f"[LTR] Loading {len(all_cand_doc_ids):,} candidate articles from corpus...")
        builder.load_corpus_subset(PROJECT_ROOT / "data" / "corpus.jsonl", all_cand_doc_ids)

        # Build Train+Dev feature blocks
        print("[LTR] Building Train+Dev training matrices...")
        X_tr_std_blocks, X_tr_tot_blocks, y_tr_blocks, grp_tr = [], [], [], []
        q_map_tr_dev = {str(q["id"]): q for q in tr_dev_queries}

        for qid in sorted(qrels_tr_dev.keys(), key=lambda x: int(x) if x.isdigit() else x):
            q_obj = q_map_tr_dev[qid]
            text = f"{(q_obj.get('title') or '').strip()} {(q_obj.get('text') or '').strip()}".strip()
            b_list = bm25_tr_dev.get(qid, [])
            d_list = bge_tr_dev.get(qid, [])
            gold_id = qrels_tr_dev.get(qid)
            cands, X_std, X_tot, y = builder.build_features_for_query(
                qid=qid, query_text=text, bm25_list=b_list, dense_list=d_list, gold_doc_id=gold_id
            )
            if len(cands) > 0:
                X_tr_std_blocks.append(X_std)
                X_tr_tot_blocks.append(X_tot)
                y_tr_blocks.append(y)
                grp_tr.append(len(cands))

        X_train_std = np.vstack(X_tr_std_blocks)
        X_train_tot = np.vstack(X_tr_tot_blocks)
        y_train_ltr = np.concatenate(y_tr_blocks)

        # Train LTR-Standard
        print("[LTR-Standard] Fitting LambdaMART model...")
        ranker_std = LambdaMARTRanker(variant="standard", seed=42)
        ranker_std.fit(X_train_std, y_train_ltr, grp_tr)

        # Train LTR-ToT
        print("[LTR-ToT] Fitting LambdaMART model...")
        ranker_tot = LambdaMARTRanker(variant="tot", seed=42)
        ranker_tot.fit(X_train_tot, y_train_ltr, grp_tr)

        # Predict on Test queries
        print("[LTR] Scoring Test queries...")
        run_ltr_std: Dict[str, List[Tuple[str, float]]] = {}
        run_ltr_tot: Dict[str, List[Tuple[str, float]]] = {}
        q_map_test = {str(q["id"]): q for q in test_queries}

        for qid in sorted(qrels_test.keys(), key=lambda x: int(x) if x.isdigit() else x):
            q_obj = q_map_test[qid]
            text = f"{(q_obj.get('title') or '').strip()} {(q_obj.get('text') or '').strip()}".strip()
            b_list = run_e1.get(qid, [])
            d_list = run_e3.get(qid, [])
            # Ground truth is never used for feature building at test time
            cands, X_std, X_tot, _ = builder.build_features_for_query(
                qid=qid, query_text=text, bm25_list=b_list, dense_list=d_list, gold_doc_id=None
            )
            if len(cands) > 0:
                run_ltr_std[qid] = ranker_std.rank_candidates(cands, X_std, max_k=1000)
                run_ltr_tot[qid] = ranker_tot.rank_candidates(cands, X_tot, max_k=1000)
            else:
                run_ltr_std[qid] = []
                run_ltr_tot[qid] = []

        with open(ltr_std_pkl, "wb") as f:
            pickle.dump(run_ltr_std, f)
        write_trec_run(run_ltr_std, runs_dir / "ltr_standard_test.run", run_name="ltr_standard_test")

        with open(ltr_tot_pkl, "wb") as f:
            pickle.dump(run_ltr_tot, f)
        write_trec_run(run_ltr_tot, runs_dir / "ltr_tot_test.run", run_name="ltr_tot_test")

    # 8. Evaluate all systems against test_qrels.txt
    print("\n" + "=" * 80)
    print("EVALUATION OF ALL 7 SYSTEMS ON BLIND TEST SPLIT")
    print("=" * 80)

    systems = {
        "E1: BM25 (Pyserini)": run_e1,
        "E2: MiniLM (Doc-level)": run_e2,
        "E3: BGE-M3 (Passage MAX)": run_e3,
        "E4: BM25 + BGE-M3 Fixed RRF": run_e4,
        "Adaptive: Random Forest RRF": run_adaptive,
        "LTR-Standard (LambdaMART)": run_ltr_std,
        "LTR-ToT (+ Uncertainty)": run_ltr_tot,
    }

    all_means = {}
    all_per_q = {}
    for name, run_dict in systems.items():
        means, per_q, _ = evaluate_run(run_dict, qrels_test, max_k=1000)
        all_means[name] = means
        all_per_q[name] = per_q

    # Statistical significance vs E1 and E4
    ref_e1_ndcg = all_per_q["E1: BM25 (Pyserini)"]["ndcg@1000"]
    ref_e4_ndcg = all_per_q["E4: BM25 + BGE-M3 Fixed RRF"]["ndcg@1000"]

    results_table = []
    print(f"\n{'System':<32} | {'NDCG@1000':<10} | {'MRR@1000':<9} | {'R@10':<7} | {'R@100':<7} | {'R@1000':<7} | {'Delta vs E1':<12} | {'Delta vs E4':<12}")
    print("-" * 115)

    for name in systems:
        m = all_means[name]
        ndcg_arr = all_per_q[name]["ndcg@1000"]

        if name == "E1: BM25 (Pyserini)":
            diff_e1_str = "Baseline"
        else:
            p_e1 = paired_bootstrap_test(ndcg_arr, ref_e1_ndcg, num_resamples=10000, seed=42)
            star = "***" if p_e1["p_value"] < 0.001 else "**" if p_e1["p_value"] < 0.01 else "*" if p_e1["p_value"] < 0.05 else ""
            diff_e1_str = f"{p_e1['mean_diff']:+.4f} (p={p_e1['p_value']:.4f}{star})"

        if name == "E4: BM25 + BGE-M3 Fixed RRF":
            diff_e4_str = "Champion"
        else:
            p_e4 = paired_bootstrap_test(ndcg_arr, ref_e4_ndcg, num_resamples=10000, seed=42)
            star = "***" if p_e4["p_value"] < 0.001 else "**" if p_e4["p_value"] < 0.01 else "*" if p_e4["p_value"] < 0.05 else ""
            diff_e4_str = f"{p_e4['mean_diff']:+.4f} (p={p_e4['p_value']:.4f}{star})"

        print(f"{name:<32} | {m['ndcg@1000']:<10.4f} | {m['mrr@1000']:<9.4f} | {m['recall@10']:<7.4f} | {m['recall@100']:<7.4f} | {m['recall@1000']:<7.4f} | {diff_e1_str:<12} | {diff_e4_str:<12}")

        results_table.append({
            "system": name,
            "ndcg@1000": m["ndcg@1000"],
            "mrr@1000": m["mrr@1000"],
            "recall@10": m["recall@10"],
            "recall@100": m["recall@100"],
            "recall@1000": m["recall@1000"],
            "delta_vs_e1": diff_e1_str,
            "delta_vs_e4": diff_e4_str,
        })

    # Save to CSV
    csv_path = results_dir / "final_test_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_table[0].keys()))
        writer.writeheader()
        writer.writerows(results_table)
    print(f"\nSaved CSV results to {csv_path}")

    # 9. Failure Analysis: Top 10 Helped and Top 10 Hurt by E4 vs BM25
    print("\n" + "=" * 80)
    print("FAILURE ANALYSIS: E4 vs BM25 (E1)")
    print("=" * 80)

    per_query_deltas = []
    q_map_test = {str(q["id"]): q for q in test_queries}
    for qid in sorted(qrels_test.keys(), key=lambda x: int(x) if x.isdigit() else x):
        gold_id = qrels_test[qid]
        b_ret = [d for d, _ in run_e1.get(qid, [])]
        e4_ret = [d for d, _ in run_e4.get(qid, [])]

        b_rank = b_ret.index(gold_id) + 1 if gold_id in b_ret else 1001
        e4_rank = e4_ret.index(gold_id) + 1 if gold_id in e4_ret else 1001

        b_ndcg = 1.0 / np.log2(b_rank + 1) if b_rank <= 1000 else 0.0
        e4_ndcg = 1.0 / np.log2(e4_rank + 1) if e4_rank <= 1000 else 0.0
        delta = e4_ndcg - b_ndcg

        per_query_deltas.append({
            "qid": qid,
            "query_text": f"{(q_map_test[qid].get('title') or '').strip()} {(q_map_test[qid].get('text') or '').strip()}".strip(),
            "gold_id": gold_id,
            "bm25_rank": b_rank,
            "e4_rank": e4_rank,
            "bm25_ndcg": b_ndcg,
            "e4_ndcg": e4_ndcg,
            "delta_ndcg": delta
        })

    per_query_deltas.sort(key=lambda x: x["delta_ndcg"], reverse=True)

    print("\n[TOP 10 QUERIES WHERE E4 HELPS MOST VS BM25]:")
    for item in per_query_deltas[:10]:
        print(f"  QID {item['qid']:<5}: Delta = {item['delta_ndcg']:+.4f} | BM25 rank: {item['bm25_rank']} -> E4 rank: {item['e4_rank']}")
        print(f"    Text: {item['query_text'][:100]}...")

    print("\n[TOP 10 QUERIES WHERE E4 HURTS MOST VS BM25]:")
    for item in per_query_deltas[-10:]:
        print(f"  QID {item['qid']:<5}: Delta = {item['delta_ndcg']:+.4f} | BM25 rank: {item['bm25_rank']} -> E4 rank: {item['e4_rank']}")
        print(f"    Text: {item['query_text'][:100]}...")

    # Save summary JSON
    summary_data = {
        "results_table": results_table,
        "top_helped": per_query_deltas[:10],
        "top_hurt": per_query_deltas[-10:],
    }
    with open(results_dir / "final_test_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Saved full test analysis JSON to {results_dir / 'final_test_results.json'}")


if __name__ == "__main__":
    main()
