"""
Step 6: LambdaMART Learning-to-Rank Benchmark.
Runs 5-fold cross-validation over Train + Dev (300 queries).
Candidate pool: K=500 candidates per retriever (BM25 top-500 + BGE-M3 top-500).

Compares:
1. LTR-standard: 13 generic features (scores, ranks, margins, title similarity, token coverage, agreement, RRF).
2. LTR-ToT: 18 features (generic + hedge density, hedge count, negation present, negation count, query length).

Hyperparameters:
- Small trees: num_leaves=15
- Strong regularization: min_child_samples=20, reg_alpha=1.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8
- Objective: lambdarank
"""

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from eval.evaluator import evaluate_run, load_qrels, paired_bootstrap_test, write_trec_run
from ltr.dataset import LTRDatasetBuilder, STANDARD_FEATURE_NAMES, TOT_FEATURE_NAMES
from ltr.lambdamart import LambdaMARTRanker, run_cross_validated_ltr


def load_queries_jsonl(jsonl_path: Path) -> List[Dict]:
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries


def main():
    cfg = get_config()
    candidate_k = cfg["ltr"].get("candidate_k", 500)
    runs_dir = PROJECT_ROOT / "runs"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"STEP 6: LAMBDAMART LTR BENCHMARK (K={candidate_k}, 5-FOLD CV ON TRAIN+DEV)")
    print("=" * 80)

    # 1. Load Train and Dev data
    q_tr = load_queries_jsonl(PROJECT_ROOT / "data" / "train" / "queries.jsonl")
    q_dev = load_queries_jsonl(PROJECT_ROOT / "data" / "dev" / "queries.jsonl")
    queries_all = q_tr + q_dev

    qrels_tr = load_qrels(PROJECT_ROOT / "data" / "train" / "qrel.txt")
    qrels_dev = load_qrels(PROJECT_ROOT / "data" / "dev" / "qrel.txt")
    qrels_all = {**qrels_tr, **qrels_dev}

    # 2. Load Retriever Runs for Train and Dev
    with open(runs_dir / "bm25_train.pkl", "rb") as f:
        bm25_tr = pickle.load(f)
    with open(runs_dir / "bm25_dev.pkl", "rb") as f:
        bm25_dev = pickle.load(f)
    bm25_all = {**bm25_tr, **bm25_dev}

    with open(runs_dir / "bge_m3_train.pkl", "rb") as f:
        bge_tr = pickle.load(f)
    with open(runs_dir / "bge_m3_dev.pkl", "rb") as f:
        bge_dev = pickle.load(f)
    bge_all = {**bge_tr, **bge_dev}

    # 3. Collect Candidate Documents across all 300 queries
    print(f"\nCollecting candidate documents (top-{candidate_k} BM25 + top-{candidate_k} BGE-M3)...")
    candidate_doc_ids = set()
    for qid in qrels_all:
        candidate_doc_ids.update([d for d, _ in bm25_all.get(qid, [])[:candidate_k]])
        candidate_doc_ids.update([d for d, _ in bge_all.get(qid, [])[:candidate_k]])
    print(f"Total unique candidate articles to load: {len(candidate_doc_ids):,}")

    t0 = time.time()
    builder = LTRDatasetBuilder(candidate_k=candidate_k)
    builder.load_corpus_subset(PROJECT_ROOT / "data" / "corpus.jsonl", candidate_doc_ids)
    print(f"Loaded candidate document texts in {time.time()-t0:.1f}s.")

    # 4. Precompute features for all queries
    print("\nPrecomputing features for all 300 queries...")
    t_feat = time.time()
    per_query_candidates = {}
    per_query_X_std = {}
    per_query_X_tot = {}
    per_query_y = {}
    q_map = {str(q["id"]): q for q in queries_all}

    for qid in qrels_all:
        q_obj = q_map[qid]
        text = f"{(q_obj.get('title') or '').strip()} {(q_obj.get('text') or '').strip()}".strip()
        b_list = bm25_all.get(qid, [])
        d_list = bge_all.get(qid, [])
        gold_id = qrels_all.get(qid)
        cands, X_std, X_tot, y = builder.build_features_for_query(
            qid=qid,
            query_text=text,
            bm25_list=b_list,
            dense_list=d_list,
            gold_doc_id=gold_id
        )
        per_query_candidates[qid] = cands
        per_query_X_std[qid] = X_std
        per_query_X_tot[qid] = X_tot
        per_query_y[qid] = y
    print(f"Extracted feature matrices in {time.time()-t_feat:.1f}s.")

    # 5. Run LTR-Standard
    print("\n" + "=" * 80)
    print("RUNNING LTR-STANDARD (13 GENERIC FEATURES)")
    print("=" * 80)
    t_std = time.time()
    res_standard = run_cross_validated_ltr(
        queries_data=queries_all,
        qrels=qrels_all,
        bm25_runs=bm25_all,
        dense_runs=bge_all,
        builder=builder,
        variant="standard",
        n_splits=5,
        seed=42,
        precomputed_data=(per_query_candidates, per_query_X_std, per_query_y)
    )
    m_std = res_standard["means"]
    print(f"LTR-Standard CV completed in {time.time()-t_std:.1f}s.")
    print(f"  NDCG@1000:   {m_std['ndcg@1000']:.4f}")
    print(f"  MRR@1000:    {m_std['mrr@1000']:.4f}")
    print(f"  Recall@1000: {m_std['recall@1000']:.4f}")
    print(f"  Recall@100:  {m_std['recall@100']:.4f}")
    print(f"  Recall@10:   {m_std.get('recall@10', 0.0):.4f}")

    print("\n[LTR-Standard Feature Importance (Gain)]:")
    for feat, imp in list(res_standard["feature_importances"].items()):
        print(f"  {feat:<26}: {imp:>10.2f}")

    # 6. Run LTR-ToT
    print("\n" + "=" * 80)
    print("RUNNING LTR-ToT (18 FEATURES: GENERIC + ToT UNCERTAINTY)")
    print("=" * 80)
    t_tot = time.time()
    res_tot = run_cross_validated_ltr(
        queries_data=queries_all,
        qrels=qrels_all,
        bm25_runs=bm25_all,
        dense_runs=bge_all,
        builder=builder,
        variant="tot",
        n_splits=5,
        seed=42,
        precomputed_data=(per_query_candidates, per_query_X_tot, per_query_y)
    )
    m_tot = res_tot["means"]
    print(f"LTR-ToT CV completed in {time.time()-t_tot:.1f}s.")
    print(f"  NDCG@1000:   {m_tot['ndcg@1000']:.4f}")
    print(f"  MRR@1000:    {m_tot['mrr@1000']:.4f}")
    print(f"  Recall@1000: {m_tot['recall@1000']:.4f}")
    print(f"  Recall@100:  {m_tot['recall@100']:.4f}")
    print(f"  Recall@10:   {m_tot.get('recall@10', 0.0):.4f}")

    print("\n[LTR-ToT Feature Importance (Gain)]:")
    for feat, imp in list(res_tot["feature_importances"].items()):
        is_tot = " <-- [ToT UNCERTAINTY]" if feat in ["hedge_density", "hedge_count", "negation_present", "negation_count", "query_length_words"] else ""
        print(f"  {feat:<26}: {imp:>10.2f}{is_tot}")

    # 6. Significance test between LTR-ToT and LTR-Standard
    p_diff = paired_bootstrap_test(
        res_tot["per_query_ndcg"],
        res_standard["per_query_ndcg"],
        num_resamples=10000,
        seed=42
    )
    print("\n" + "=" * 80)
    print("COMPARISON: LTR-ToT vs LTR-STANDARD")
    print(f"  Delta NDCG@1000: {p_diff['mean_diff']:+.4f}")
    print(f"  95% CI: [{p_diff['ci_lower']:+.4f}, {p_diff['ci_upper']:+.4f}]")
    print(f"  p-value: {p_diff['p_value']:.4f}")
    print("=" * 80)

    # Save Dev runs for report
    dev_qids = set(qrels_dev.keys())
    ltr_std_dev = {q: docs for q, docs in res_standard["runs"].items() if q in dev_qids}
    ltr_tot_dev = {q: docs for q, docs in res_tot["runs"].items() if q in dev_qids}

    with open(runs_dir / "ltr_standard_dev.pkl", "wb") as f:
        pickle.dump(ltr_std_dev, f)
    write_trec_run(ltr_std_dev, runs_dir / "ltr_standard_dev.run", run_name="ltr_standard_dev")

    with open(runs_dir / "ltr_tot_dev.pkl", "wb") as f:
        pickle.dump(ltr_tot_dev, f)
    write_trec_run(ltr_tot_dev, runs_dir / "ltr_tot_dev.run", run_name="ltr_tot_dev")

    # Save summary
    ltr_summary = {
        "candidate_k": candidate_k,
        "standard_metrics": m_std,
        "tot_metrics": m_tot,
        "bootstrap_tot_vs_standard": p_diff,
        "standard_feature_importances": res_standard["feature_importances"],
        "tot_feature_importances": res_tot["feature_importances"]
    }
    with open(results_dir / "ltr_cross_validation_results.json", "w", encoding="utf-8") as f:
        json.dump(ltr_summary, f, indent=2)
    print(f"\nSaved LTR CV results to {results_dir / 'ltr_cross_validation_results.json'}")


if __name__ == "__main__":
    main()
