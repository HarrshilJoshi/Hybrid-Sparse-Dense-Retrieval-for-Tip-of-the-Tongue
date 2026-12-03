"""
TREC 2025 Tip-of-the-Tongue Retrieval Benchmark Runner.
Executes individual experiments:
  E1: BM25 (Pyserini, k1=0.8, b=1.0)
  E2: MiniLM (all-MiniLM-L6-v2)
  E3: BGE-M3 passage retrieval (MAX pooling)
  E4: BM25 + BGE-M3 fixed fusion (tuned baseline)
  E5: Existing E8 adaptive fusion (Decision Tree)
  E6: BM25 + BGE-M3 + ColBERT diagnostic & fusion
  E7: LambdaMART standard features
  E8: LambdaMART + ToT uncertainty features
  E9: Full system (best ensemble)

Usage:
  python scripts/run_experiment.py --exp E1 --split dev
  python scripts/run_experiment.py --exp E7
  python scripts/run_experiment.py --all
"""
import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from eval.evaluator import (
    compute_single_query_metrics,
    evaluate_run,
    load_qrels,
    paired_bootstrap_test,
    paired_t_test,
    read_trec_run,
    write_trec_run,
)
from fusion.adaptive_fusion import AdaptiveFusionExperiment, extract_rich_query_features
from fusion.rrf_fusion import tune_fixed_rrf_on_dev, weighted_rrf_fusion
from fusion.score_fusion import linear_score_fusion
from ltr.dataset import LTRDatasetBuilder, STANDARD_FEATURE_NAMES, TOT_FEATURE_NAMES
from ltr.lambdamart import LambdaMARTRanker, run_cross_validated_ltr
from retrievers.bge_m3_retriever import BGEM3PassageRetriever
from retrievers.bm25_retriever import BM25Retriever
from retrievers.colbert_diagnostic import run_colbert_recall_diagnostic
from retrievers.minilm_retriever import MiniLMRetriever

def load_queries_jsonl(jsonl_path: Path) -> List[Dict[str, Any]]:
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries

def load_or_run_retriever(
    retriever_name: str,
    split: str,
    queries: List[Dict[str, Any]],
    cfg: Dict[str, Any]
) -> Dict[str, List[Tuple[str, float]]]:
    """Loads precomputed run from runs/ if available, or executes retriever."""
    runs_dir = Path(cfg["paths"]["runs_dir"])
    pkl_path = runs_dir / f"{retriever_name}_{split}.pkl"
    trec_path = runs_dir / f"{retriever_name}_{split}.run"

    if pkl_path.exists():
        print(f"[{retriever_name.upper()}] Loading cached run from {pkl_path}...")
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    print(f"[{retriever_name.upper()}] Running retrieval on {split} ({len(queries)} queries)...")
    t0 = time.time()

    if retriever_name == "bm25":
        retriever = BM25Retriever()
        run_dict = retriever.retrieve_batch(queries, top_k=cfg["bm25"]["top_k"])
    elif retriever_name == "dense":
        retriever = MiniLMRetriever()
        run_dict = retriever.retrieve_batch(queries, top_k=cfg["minilm"]["top_k"])
    elif retriever_name == "bge_m3":
        retriever = BGEM3PassageRetriever()
        run_dict = retriever.retrieve_batch(
            queries,
            top_k=cfg["bge_m3"]["top_docs"],
            top_passages=cfg["bge_m3"]["top_passages"]
        )
    else:
        raise ValueError(f"Unknown retriever: {retriever_name}")

    elapsed = time.time() - t0
    print(f"[{retriever_name.upper()}] Retrieval completed in {elapsed:.2f}s.")

    # Save outputs
    with open(pkl_path, "wb") as f:
        pickle.dump(run_dict, f)
    write_trec_run(run_dict, trec_path, run_name=f"{retriever_name}_{split}")
    return run_dict

def run_experiment(exp_id: str, splits: List[str] = ["dev"]) -> Dict[str, Any]:
    cfg = get_config()
    print("=" * 80)
    print(f"EXECUTING EXPERIMENT: {exp_id} on splits: {splits}")
    print("=" * 80)

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = {}

    for split in splits:
        q_path = Path(cfg["paths"][f"{split}_queries"])
        qrel_path = Path(cfg["paths"][f"{split}_qrels"])
        queries = load_queries_jsonl(q_path)
        qrels = load_qrels(qrel_path)

        if exp_id == "E1":
            # BM25 baseline
            run_data = load_or_run_retriever("bm25", split, queries, cfg)

        elif exp_id == "E2":
            # MiniLM dense baseline
            run_data = load_or_run_retriever("dense", split, queries, cfg)

        elif exp_id in ["E3", "E3_mean_top2"]:
            # BGE-M3 passage retrieval (MAX pooling or mean_top2 ablation)
            agg = "mean_top2" if exp_id == "E3_mean_top2" else "max"
            retriever_name = f"bge_m3_{agg}" if agg != "max" else "bge_m3"
            pkl_path = Path(cfg["paths"]["runs_dir"]) / f"{retriever_name}_{split}.pkl"
            
            if pkl_path.exists():
                print(f"[BGE-M3] Loading cached run from {pkl_path}...")
                with open(pkl_path, "rb") as f:
                    run_data = pickle.load(f)
            else:
                print(f"[BGE-M3] Running full-corpus passage retrieval with {agg} pooling ({split})...")
                retriever = BGEM3PassageRetriever(aggregation=agg)
                run_data = retriever.retrieve_batch(
                    queries,
                    top_k=cfg["bge_m3"]["top_docs"],
                    top_passages=cfg["bge_m3"]["top_passages"]
                )
                with open(pkl_path, "wb") as f:
                    pickle.dump(run_data, f)

        elif exp_id == "E4":
            # BM25 + BGE-M3 fixed fusion
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            bge_run = load_or_run_retriever("bge_m3", split, queries, cfg)
            tuned_params_path = Path(cfg["paths"]["base_dir"]) / "configs" / "tuned_rrf_dev.json"
            
            if split == "dev":
                print("[E4] Tuning fixed-weighted RRF on DEV split...")
                best_k, best_alpha, best_ndcg = tune_fixed_rrf_on_dev(bm25_run, bge_run, qrels)
                print(f"[E4] Tuned optimal DEV RRF parameters: k={best_k}, alpha={best_alpha} (NDCG@1000={best_ndcg:.4f})")
                with open(tuned_params_path, "w", encoding="utf-8") as f:
                    json.dump({"k": best_k, "alpha": best_alpha, "dev_ndcg": best_ndcg}, f, indent=2)
            else:
                if tuned_params_path.exists():
                    with open(tuned_params_path, "r", encoding="utf-8") as f:
                        params = json.load(f)
                    best_k, best_alpha = params["k"], params["alpha"]
                    print(f"[E4] Using DEV-tuned parameters for {split}: k={best_k}, alpha={best_alpha}")
                else:
                    best_k, best_alpha = 10, 0.6
                    print(f"[E4] Using default parameters: k={best_k}, alpha={best_alpha}")

            run_data = weighted_rrf_fusion(bm25_run, bge_run, k=best_k, alpha=best_alpha)

        elif exp_id == "E5":
            # Existing E8 Adaptive Fusion (Decision Tree on BM25 + MiniLM)
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            dense_run = load_or_run_retriever("dense", split, queries, cfg)
            # Load Dev-tuned parameters or run adaptive
            with open(cfg["paths"]["runs_dir"] + f"/adaptive_e8_{split}.pkl", "rb") as f:
                run_data = pickle.load(f)

        elif exp_id == "E8b":
            # Priority 3: Enhanced Adaptive Fusion Benchmark
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            bge_run = load_or_run_retriever("bge_m3", split, queries, cfg)
            
            # 1. Evaluate fixed weighted RRF baseline
            best_k, best_alpha, fixed_ndcg = tune_fixed_rrf_on_dev(bm25_run, bge_run, qrels)
            fixed_run = weighted_rrf_fusion(bm25_run, bge_run, k=best_k, alpha=best_alpha)
            fixed_means, _, _ = evaluate_run(fixed_run, qrels)
            print(f"\n[E8b BASELINE] Dev-Tuned Fixed Weighted RRF (k={best_k}, alpha={best_alpha}):")
            print(f"  NDCG@1000: {fixed_means['ndcg@1000']:.4f} | MRR: {fixed_means['mrr@1000']:.4f} | R@1000: {fixed_means['recall@1000']:.4f}")

            # 2. Extract rich features and oracle alphas
            print("\n[E8b] Extracting rich query features (uncertainty + score distribution)...")
            features_dict = {}
            for q_obj in queries:
                qid = str(q_obj["id"])
                b_list = bm25_run.get(qid, [])
                d_list = bge_run.get(qid, [])
                features_dict[qid] = extract_rich_query_features(q_obj, b_list, d_list)

            # Compute oracle alphas
            oracle_alphas = {}
            for qid, gid in qrels.items():
                b_list = bm25_run.get(qid, [])
                d_list = bge_run.get(qid, [])
                best_a = 0.5
                best_recip = -1.0
                for a in [round(x * 0.1, 1) for x in range(11)]:
                    single_fused = weighted_rrf_fusion({qid: b_list}, {qid: d_list}, k=best_k, alpha=a)
                    ranks = [r for r, (did, _) in enumerate(single_fused.get(qid, []), 1) if did == gid]
                    rr = 1.0 / ranks[0] if ranks else 0.0
                    if rr > best_recip:
                        best_recip = rr
                        best_a = a
                oracle_alphas[qid] = best_a

            exp_runner = AdaptiveFusionExperiment(k_val=best_k, seed=cfg["seed"])
            models = ["decision_tree", "random_forest", "gradient_boosting"]
            feature_sets = ["uncertainty_only", "retrieval_only", "combined"]
            e8b_results = {}

            print("\n" + "=" * 80)
            print("E8b MODEL & FEATURE SET COMPARISON (5-FOLD CV ON DEV)")
            print(f"{'Model':<20} | {'Feature Set':<18} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'vs Fixed RRF':<12}")
            print("-" * 80)

            best_e8b_ndcg = -1.0
            best_e8b_run = fixed_run

            for m in models:
                for fs in feature_sets:
                    res = exp_runner.evaluate_cv(
                        features_dict=features_dict,
                        oracle_alphas=oracle_alphas,
                        bm25_runs=bm25_run,
                        dense_runs=bge_run,
                        qrels=qrels,
                        model_name=m,
                        feature_set_name=fs,
                        n_splits=5
                    )
                    m_ndcg = res["means"]["ndcg@1000"]
                    m_mrr = res["means"]["mrr@1000"]
                    diff = m_ndcg - fixed_means["ndcg@1000"]
                    print(f"{m:<20} | {fs:<18} | {m_ndcg:<10.4f} | {m_mrr:<10.4f} | {diff:>+10.4f}")
                    e8b_results[f"{m}_{fs}"] = res["means"]
                    if m_ndcg > best_e8b_ndcg:
                        best_e8b_ndcg = m_ndcg
                        best_e8b_run = weighted_rrf_fusion(bm25_run, bge_run, k=best_k, alpha=res["predicted_alphas"])

            print("=" * 80)
            with open(results_dir / f"E8b_{split}_comparison.json", "w", encoding="utf-8") as f:
                json.dump(e8b_results, f, indent=2)
            run_data = best_e8b_run

        elif exp_id == "E6":
            # ColBERT diagnostic
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            dense_run = load_or_run_retriever("bge_m3", split, queries, cfg)
            diag = run_colbert_recall_diagnostic(qrels, bm25_run, dense_run, top_k=100)
            print("[COLBERT DIAGNOSTIC RESULTS]:")
            print(json.dumps(diag, indent=2))
            with open(results_dir / "colbert_diagnostic.json", "w", encoding="utf-8") as f:
                json.dump(diag, f, indent=2)
            # Default fallback run
            run_data = weighted_rrf_fusion(bm25_run, dense_run, k=10, alpha=0.6)

        elif exp_id in ["E7", "E8"]:
            # LambdaMART Reranker
            variant = "standard" if exp_id == "E7" else "tot"
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            bge_run = load_or_run_retriever("bge_m3", split, queries, cfg)

            builder = LTRDatasetBuilder(candidate_k=cfg["ltr"]["candidate_k"])
            candidate_docs = set()
            for qid, docs in bm25_run.items():
                candidate_docs.update([d for d, _ in docs[:cfg["ltr"]["candidate_k"]]])
            for qid, docs in bge_run.items():
                candidate_docs.update([d for d, _ in docs[:cfg["ltr"]["candidate_k"]]])

            builder.load_corpus_subset(Path(cfg["paths"]["corpus_jsonl"]), candidate_docs)

            # Evaluate cross-validated LTR
            cv_res = run_cross_validated_ltr(
                queries_data=queries,
                qrels=qrels,
                bm25_runs=bm25_run,
                dense_runs=bge_run,
                builder=builder,
                variant=variant,
                n_splits=cfg["ltr"]["cv_folds"],
                seed=cfg["seed"]
            )
            run_data = cv_res["runs"]
            print(f"\n[LTR {exp_id} FEATURE IMPORTANCE (GAIN)]:")
            for feat, imp in list(cv_res["feature_importances"].items())[:10]:
                print(f"  {feat:<25}: {imp:.4f}")

        elif exp_id == "E9":
            # Full system: LTR-ToT reranker over hybrid candidates
            bm25_run = load_or_run_retriever("bm25", split, queries, cfg)
            bge_run = load_or_run_retriever("bge_m3", split, queries, cfg)

            builder = LTRDatasetBuilder(candidate_k=cfg["ltr"]["candidate_k"])
            candidate_docs = set()
            for qid, docs in bm25_run.items():
                candidate_docs.update([d for d, _ in docs[:cfg["ltr"]["candidate_k"]]])
            for qid, docs in bge_run.items():
                candidate_docs.update([d for d, _ in docs[:cfg["ltr"]["candidate_k"]]])

            builder.load_corpus_subset(Path(cfg["paths"]["corpus_jsonl"]), candidate_docs)
            cv_res = run_cross_validated_ltr(
                queries_data=queries,
                qrels=qrels,
                bm25_runs=bm25_run,
                dense_runs=bge_run,
                builder=builder,
                variant="tot",
                n_splits=5,
                seed=cfg["seed"]
            )
            run_data = cv_res["runs"]

        else:
            raise ValueError(f"Unknown experiment: {exp_id}")

        means, per_q, qids = evaluate_run(run_data, qrels)
        all_metrics[split] = means
        print(f"\n[METRICS: {exp_id} - {split.upper()}]")
        print(f"  NDCG@1000:   {means['ndcg@1000']:.4f}")
        print(f"  MRR@1000:    {means['mrr@1000']:.4f}")
        print(f"  Recall@1000: {means['recall@1000']:.4f}")
        print(f"  Recall@100:  {means['recall@100']:.4f}")
        print(f"  Recall@10:   {means.get('recall@10', 0.0):.4f}")
        print(f"  Success@10:  {means['success@10']:.4f}")

        # Save run in TREC and pickle formats
        exp_name_map = {
            "E1": f"bm25_{split}",
            "E2": f"dense_{split}",
            "E3": f"bge_m3_{split}",
            "E3_mean_top2": f"bge_m3_mean_top2_{split}",
            "E4": f"fusion_e4_{split}",
            "E5": f"adaptive_e8_{split}",
            "E6": f"colbert_{split}",
            "E7": f"ltr_standard_{split}",
            "E8": f"ltr_tot_{split}",
            "E8b": f"e8b_{split}",
            "E9": f"full_system_{split}"
        }
        run_name = exp_name_map.get(exp_id, f"{exp_id.lower()}_{split}")
        trec_run_path = Path(cfg["paths"]["runs_dir"]) / f"{run_name}.run"
        pkl_run_path = Path(cfg["paths"]["runs_dir"]) / f"{run_name}.pkl"
        write_trec_run(run_data, trec_run_path, run_name=run_name)
        with open(pkl_run_path, "wb") as f:
            pickle.dump(run_data, f)

        # Save per-query CSV for failure analysis
        csv_path = results_dir / f"{exp_id}_{split}_per_query.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["qid", "gold_doc_id", "gold_rank", "ndcg@1000", "mrr@1000", "recall@1000"])
            for idx, qid in enumerate(qids):
                writer.writerow([
                    qid,
                    qrels[qid],
                    f"{per_q['gold_rank'][idx]:.1f}",
                    f"{per_q['ndcg@1000'][idx]:.4f}",
                    f"{per_q['mrr@1000'][idx]:.4f}",
                    f"{per_q['recall@1000'][idx]:.1f}",
                ])
        print(f"Saved per-query metrics to {csv_path}")

    return all_metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TREC ToT experiments")
    parser.add_argument("--exp", type=str, default="E1", help="Experiment ID: E1..E9, or all")
    parser.add_argument("--split", type=str, default="dev", help="Split: train, dev, test, all")
    args = parser.parse_args()

    splits = ["train", "dev", "test"] if args.split == "all" else [args.split]
    if args.exp == "all":
        for e in ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]:
            run_experiment(e, splits)
    else:
        run_experiment(args.exp, splits)

