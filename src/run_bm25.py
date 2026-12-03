"""
Phase 2: BM25 Baseline Retrieval (E1).
Uses Pyserini LuceneSearcher with k1=0.8, b=1.0.
Retrieves top-1000 documents for train, dev, and test splits.
Saves runs in TREC format and pickle with scores.
Evaluates metrics against qrels and compares with official BM25 runs.
"""
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import evaluate_run, paired_bootstrap_test, read_trec_run, write_trec_run

def sanitize_query(text: str) -> str:
    """
    Sanitizes natural language query text for Lucene query parser.
    Replaces syntax-breaking characters with spaces while preserving words.
    """
    # Lucene special characters: + - && || ! ( ) { } [ ] ^ " ~ * ? : \ /
    cleaned = re.sub(r'[/\\()\[\]{}:"~*?^!+&|]', ' ', text)
    # Collapse multiple whitespaces
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def load_queries(jsonl_path: Path) -> List[Dict]:
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries

def jaccard_overlap(list_a: List[str], list_b: List[str]) -> float:
    set_a = set(list_a)
    set_b = set(list_b)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)

def run_bm25_retrieval():
    print("=" * 80)
    print("PHASE 2: BM25 RETRIEVAL (E1) - PYSERINI")
    print(f"Index: {config.BM25_INDEX_DIR}")
    print(f"Parameters: k1={config.BM25_K1}, b={config.BM25_B}, top_k={config.TOP_K_RETRIEVAL}")
    print("=" * 80)

    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(str(config.BM25_INDEX_DIR))
    searcher.set_bm25(k1=config.BM25_K1, b=config.BM25_B)
    print(f"LuceneSearcher initialized. Index has {searcher.num_docs:,} documents.")

    splits = [
        ("train", config.TRAIN_JSONL, config.TRAIN_QRELS, config.OFFICIAL_RUNS_DIR / "bm25_train.run"),
        ("dev",   config.DEV_JSONL,   config.DEV_QRELS,   config.OFFICIAL_RUNS_DIR / "bm25_dev.run"),
        ("test",  config.TEST_JSONL,  config.TEST_QRELS,  config.OFFICIAL_RUNS_DIR / "bm25_test.run"),
    ]

    all_metrics = {}
    all_runs = {}

    for split, query_path, qrel_path, official_run_path in splits:
        print(f"\n>>> Running BM25 on split: {split.upper()} ({query_path.name}) <<<")
        queries = load_queries(query_path)
        print(f"Loaded {len(queries)} queries.")

        run_dict: Dict[str, List[Tuple[str, float]]] = {}
        for q in queries:
            qid = str(q["id"])
            title = (q.get("title") or "").strip()
            text = (q.get("text") or "").strip()
            # As per benchmark guidelines: query title + " " + query text
            raw_query = f"{title} {text}".strip()
            query_str = sanitize_query(raw_query)

            hits = searcher.search(query_str, k=config.TOP_K_RETRIEVAL)
            run_dict[qid] = [(hit.docid, float(hit.score)) for hit in hits]

        all_runs[split] = run_dict

        # Save TREC run
        trec_out = config.RUNS_DIR / f"bm25_{split}.run"
        write_trec_run(run_dict, trec_out, run_name=f"pyserini_bm25_{split}")
        print(f"Saved TREC run: {trec_out}")

        # Save pickle run
        pkl_out = config.RUNS_DIR / f"bm25_{split}.pkl"
        with open(pkl_out, "wb") as f:
            pickle.dump(run_dict, f)
        print(f"Saved pickle run: {pkl_out}")

        # Evaluate against qrels
        means, per_q, qids = evaluate_run(run_dict, qrel_path, max_k=config.TOP_K_RETRIEVAL)
        all_metrics[split] = means
        print(f"\n[METRICS: E1 BM25 - {split.upper()}]")
        print(f"  NDCG@1000:   {means['ndcg@1000']:.4f}")
        print(f"  MRR@1000:    {means['mrr@1000']:.4f}")
        print(f"  Recall@1000: {means['recall@1000']:.4f}")
        print(f"  Recall@100:  {means['recall@100']:.4f}")
        print(f"  Success@10:  {means['success@10']:.4f}")

        # Compare with official BM25 run
        if official_run_path.exists():
            off_means, off_per_q, off_qids = evaluate_run(official_run_path, qrel_path, max_k=config.TOP_K_RETRIEVAL)
            print(f"\n[COMPARISON WITH OFFICIAL BM25 - {split.upper()}]")
            print(f"  Metric Differences (Our BM25 vs Official BM25):")
            for m in ["ndcg@1000", "mrr@1000", "recall@1000", "recall@100", "success@10"]:
                diff = means[m] - off_means[m]
                print(f"    {m:<12}: Ours={means[m]:.4f} | Official={off_means[m]:.4f} | Diff={diff:+.4f}")

            # Overlap analysis
            off_run_dict = read_trec_run(official_run_path)
            jaccard_top10 = []
            jaccard_top100 = []
            for qid in qids:
                our_docs = [d for d, _ in run_dict.get(qid, [])]
                off_docs = [d for d, _ in off_run_dict.get(qid, [])]
                jaccard_top10.append(jaccard_overlap(our_docs[:10], off_docs[:10]))
                jaccard_top100.append(jaccard_overlap(our_docs[:100], off_docs[:100]))

            print(f"  Retrieval Set Agreement:")
            print(f"    Mean Top-10 Jaccard Overlap:  {np.mean(jaccard_top10):.4f}")
            print(f"    Mean Top-100 Jaccard Overlap: {np.mean(jaccard_top100):.4f}")

            # Statistical bootstrap difference
            boot = paired_bootstrap_test(per_q["ndcg@1000"], off_per_q["ndcg@1000"], num_resamples=10000, seed=config.RANDOM_SEED)
            print(f"  Bootstrap Test (Ours vs Official on NDCG@1000):")
            print(f"    Mean Diff: {boot['mean_diff']:+.4f}, 95% CI: [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}], p={boot['p_value']:.4f}")

    # Save summary metrics to results/
    metrics_file = config.RESULTS_DIR / "bm25_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved metrics summary to {metrics_file}")
    print("=" * 80)
    print("PHASE 2 BM25 RETRIEVAL COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_bm25_retrieval()
