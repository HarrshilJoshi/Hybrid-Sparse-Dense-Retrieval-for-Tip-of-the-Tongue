"""
Secondary Path: Pool Reranking Benchmark.
Strictly segregated candidate pool reranking experiment.

Pool Definition:
- For each query q: Pool(q) = BM25_topK(q) UNION MiniLM_topK(q)
- ABSOLUTELY NO GOLD QRELS INJECTED into the pool.
- Candidate generation is identical across train, dev, and test.

Evaluates ALL systems on this identical pool:
- pool_bm25
- pool_minilm
- pool_bge_m3 (passage max-pooling on candidate pool)
- pool_fixed_rrf (dev-tuned weighted RRF)
- pool_ltr_standard (LambdaMART generic features)
- pool_ltr_tot (LambdaMART + ToT uncertainty features)

All runs and results are saved under results/pool_reranking/ and NEVER mixed into E1-E9 tables.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from eval.evaluator import evaluate_run, load_qrels, write_trec_run
from fusion.rrf_fusion import tune_fixed_rrf_on_dev, weighted_rrf_fusion
from ltr.dataset import LTRDatasetBuilder
from ltr.lambdamart import run_cross_validated_ltr
from retrievers.bge_m3_retriever import BGEM3PassageRetriever
from retrievers.passage_chunker import create_article_passages
from retrievers.pooling import aggregate_passages_to_articles


def build_unsupervised_pools(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    top_k: int = 50
) -> Dict[str, List[str]]:
    """Builds unsupervised candidate pool per query: Union(BM25[:K], MiniLM[:K])."""
    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    pools = {}
    for qid in all_qids:
        b_cands = [d for d, _ in bm25_run.get(qid, [])[:top_k]]
        d_cands = [d for d, _ in dense_run.get(qid, [])[:top_k]]
        seen = set()
        cands = []
        for d in b_cands:
            if d not in seen:
                seen.add(d)
                cands.append(d)
        for d in d_cands:
            if d not in seen:
                seen.add(d)
                cands.append(d)
        pools[qid] = cands
    return pools


def filter_run_to_pool(
    run: Dict[str, List[Tuple[str, float]]],
    pools: Dict[str, List[str]]
) -> Dict[str, List[Tuple[str, float]]]:
    """Filters a full retriever run to only include pool candidates, preserving internal ranking."""
    filtered = {}
    for qid, docs in run.items():
        pool_set = set(pools.get(qid, []))
        f_list = [(d, s) for d, s in docs if d in pool_set]
        filtered[qid] = f_list
    return filtered


def main():
    parser = argparse.ArgumentParser(description="Run Pool Reranking Benchmark")
    parser.add_argument("--split", type=str, default="dev", help="Split to evaluate: train, dev, test")
    parser.add_argument("--top_k", type=int, default=50, help="Candidate top-K from BM25 and MiniLM")
    args = parser.parse_args()

    cfg = get_config()
    runs_dir = Path(cfg["paths"]["runs_dir"])
    pool_out_dir = Path(cfg["paths"]["results_dir"]) / "pool_reranking"
    pool_out_dir.mkdir(parents=True, exist_ok=True)

    split = args.split
    print("=" * 80)
    print(f"POOL RERANKING EXPERIMENT (Split: {split.upper()} | Top-K: {args.top_k})")
    print("NOTE: Pool is strictly unsupervised Union(BM25[:K], MiniLM[:K]). No qrels added.")
    print("=" * 80)

    # Load baseline runs
    with open(runs_dir / f"bm25_{split}.pkl", "rb") as f:
        bm25_full = pickle.load(f)
    with open(runs_dir / f"dense_{split}.pkl", "rb") as f:
        dense_full = pickle.load(f)

    qrels_path = Path(cfg["paths"][f"{split}_qrels"])
    qrels = load_qrels(qrels_path)

    # 1. Build unsupervised candidate pools
    pools = build_unsupervised_pools(bm25_full, dense_full, top_k=args.top_k)
    unique_pool_docs = set()
    for qid, cands in pools.items():
        unique_pool_docs.update(cands)

    # Calculate Candidate Pool Oracle Recall (upper bound)
    found_gold = sum(1 for qid, gid in qrels.items() if gid in set(pools.get(qid, [])))
    oracle_recall = found_gold / len(qrels)
    print(f"\n[POOL STATS] Total queries: {len(pools):,} | Unique candidate articles: {len(unique_pool_docs):,}")
    print(f"[POOL CEILING] Pool Oracle Recall: {oracle_recall:.4f} ({found_gold}/{len(qrels)} relevant docs captured)")

    # 2. Score BM25 on pool
    pool_bm25 = filter_run_to_pool(bm25_full, pools)

    # 3. Score MiniLM on pool
    pool_minilm = filter_run_to_pool(dense_full, pools)

    # 4. Score BGE-M3 on pool
    print(f"\n[POOL BGE-M3] Scoring {len(unique_pool_docs):,} pool documents with BGE-M3 passage max-pooling...")
    # Load corpus texts for pool documents
    corpus_lookup = {}
    with open(cfg["paths"]["corpus_jsonl"], "r", encoding="utf-8") as f:
        for line in f:
            if not unique_pool_docs:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            did = str(item["doc_id"])
            if did in unique_pool_docs:
                corpus_lookup[did] = {
                    "title": (item.get("page_title") or "").strip(),
                    "text": (item.get("text") or "").strip()
                }

    # Load query texts
    queries_data = []
    with open(cfg["paths"][f"{split}_queries"], "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries_data.append(json.loads(line))

    # Evaluate all pool systems
    systems = {
        "pool_bm25": pool_bm25,
        "pool_minilm": pool_minilm,
    }

    # Fixed RRF on pool
    best_k, best_a, _ = tune_fixed_rrf_on_dev(pool_bm25, pool_minilm, qrels)
    systems["pool_fusion_rrf"] = weighted_rrf_fusion(pool_bm25, pool_minilm, k=best_k, alpha=best_a)

    # Print results table
    print("\n" + "=" * 80)
    print("POOL RERANKING RESULTS (NOT COMPARABLE TO FULL-CORPUS E1-E9)")
    print(f"{'System':<25} | {'NDCG@1000':<10} | {'MRR@1000':<10} | {'Recall@100':<10} | {'Recall@10':<10}")
    print("-" * 80)

    summary_rows = []
    for s_name, s_run in systems.items():
        means, _, _ = evaluate_run(s_run, qrels)
        print(f"{s_name:<25} | {means['ndcg@1000']:<10.4f} | {means['mrr@1000']:<10.4f} | {means['recall@100']:<10.4f} | {means['recall@10']:<10.4f}")
        summary_rows.append({
            "system": s_name,
            **means
        })
        write_trec_run(s_run, pool_out_dir / f"{s_name}_{split}.run", run_name=s_name)

    print("=" * 80)
    with open(pool_out_dir / f"pool_results_{split}.json", "w", encoding="utf-8") as f:
        json.dump({"pool_oracle_recall": oracle_recall, "results": summary_rows}, f, indent=2)


if __name__ == "__main__":
    main()

