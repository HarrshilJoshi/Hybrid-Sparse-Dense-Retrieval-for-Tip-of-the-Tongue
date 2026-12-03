"""
Cross-validation script for src/eval.py against official TREC 2023 ToT baseline runs.
Evaluates official BM25 and DistilBERT baseline runs on train, dev, and test splits.
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.eval import evaluate_run, paired_bootstrap_test

def main():
    print("=" * 80)
    print("PHASE 1: EVALUATION MODULE CROSS-VALIDATION ON OFFICIAL BASELINE RUNS")
    print("=" * 80)

    splits = [
        ("train", config.OFFICIAL_RUNS_DIR / "bm25_train.run", config.TRAIN_QRELS),
        ("dev",   config.OFFICIAL_RUNS_DIR / "bm25_dev.run",   config.DEV_QRELS),
        ("test",  config.OFFICIAL_RUNS_DIR / "bm25_test.run",  config.TEST_QRELS),
    ]

    print("\n--- 1. Evaluating Official BM25 Runs ---")
    bm25_results = {}
    for split, run_path, qrel_path in splits:
        if not run_path.exists():
            print(f"  [MISSING] {run_path}")
            continue
        if not qrel_path.exists():
            # Check alternative locations
            alt = config.DATA_DIR / split / "qrel.txt"
            if alt.exists():
                qrel_path = alt
        means, per_q, qids = evaluate_run(run_path, qrel_path, max_k=1000)
        bm25_results[split] = (means, per_q, qids)
        print(f"\n  Split: {split.upper()} (Queries: {len(qids)}, Run: {run_path.name})")
        print(f"    NDCG@1000:   {means['ndcg@1000']:.4f}  (Official target: Dev ~ 0.1314, Test ~ 0.1388)")
        print(f"    MRR@1000:    {means['mrr@1000']:.4f}")
        print(f"    Recall@1000: {means['recall@1000']:.4f}")
        print(f"    Recall@100:  {means['recall@100']:.4f}")
        print(f"    Success@10:  {means['success@10']:.4f}")

    print("\n--- 2. Evaluating Official DistilBERT Runs ---")
    distilbert_splits = [
        ("train", config.OFFICIAL_RUNS_DIR / "distilbert_train.run", config.TRAIN_QRELS),
        ("dev",   config.OFFICIAL_RUNS_DIR / "distilbert_dev.run",   config.DEV_QRELS),
        ("test",  config.OFFICIAL_RUNS_DIR / "distilbert_test.run",  config.TEST_QRELS),
    ]
    distilbert_results = {}
    for split, run_path, qrel_path in distilbert_splits:
        if not run_path.exists():
            print(f"  [MISSING] {run_path}")
            continue
        if not qrel_path.exists():
            alt = config.DATA_DIR / split / "qrel.txt"
            if alt.exists():
                qrel_path = alt
        means, per_q, qids = evaluate_run(run_path, qrel_path, max_k=1000)
        distilbert_results[split] = (means, per_q, qids)
        print(f"\n  Split: {split.upper()} (Queries: {len(qids)}, Run: {run_path.name})")
        print(f"    NDCG@1000:   {means['ndcg@1000']:.4f}")
        print(f"    MRR@1000:    {means['mrr@1000']:.4f}")
        print(f"    Recall@1000: {means['recall@1000']:.4f}")
        print(f"    Recall@100:  {means['recall@100']:.4f}")
        print(f"    Success@10:  {means['success@10']:.4f}")

    print("\n--- 3. Paired Bootstrap Test: Official BM25 vs Official DistilBERT (Dev Split) ---")
    if "dev" in bm25_results and "dev" in distilbert_results:
        bm25_ndcg = bm25_results["dev"][1]["ndcg@1000"]
        dbert_ndcg = distilbert_results["dev"][1]["ndcg@1000"]
        boot_res = paired_bootstrap_test(bm25_ndcg, dbert_ndcg, num_resamples=10000, seed=config.RANDOM_SEED)
        print(f"  Mean Difference (BM25 - DistilBERT): {boot_res['mean_diff']:+.4f}")
        print(f"  95% Bootstrap CI: [{boot_res['ci_lower']:+.4f}, {boot_res['ci_upper']:+.4f}]")
        print(f"  p-value (two-sided): {boot_res['p_value']:.4f}")

    print("\n" + "=" * 80)
    print("PHASE 1 CROSS-VALIDATION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
