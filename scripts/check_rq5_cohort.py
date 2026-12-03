import json
import pickle
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import count_hedges
from src.eval import compute_single_query_metrics, load_qrels, paired_bootstrap_test

def analyze_cohort_for_split(split, bm25_file, dense_file, fusion_file, qrels_file):
    q_path = Path(f"data/{split}/queries.jsonl")
    queries = {}
    with open(q_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                queries[str(item["id"])] = item
    
    qrels = load_qrels(Path(qrels_file))
    
    with open(bm25_file, "rb") as f:
        bm25_run = pickle.load(f)
    with open(dense_file, "rb") as f:
        dense_run = pickle.load(f)
    with open(fusion_file, "rb") as f:
        fusion_run = pickle.load(f)
        
    high_hedge_qids = []
    for qid, q in queries.items():
        text = f"{q.get('title','')} {q.get('text','')}"
        if count_hedges(text) >= 3:
            high_hedge_qids.append(qid)
            
    print(f"\n--- {split.upper()} High Hedges (>=3) Cohort (N={len(high_hedge_qids)}) ---")
    
    bm25_ndcgs = [compute_single_query_metrics(bm25_run.get(qid, []), qrels[qid])["ndcg@1000"] for qid in high_hedge_qids if qid in qrels]
    dense_ndcgs = [compute_single_query_metrics(dense_run.get(qid, []), qrels[qid])["ndcg@1000"] for qid in high_hedge_qids if qid in qrels]
    fusion_ndcgs = [compute_single_query_metrics(fusion_run.get(qid, []), qrels[qid])["ndcg@1000"] for qid in high_hedge_qids if qid in qrels]
    
    bm25_r1000 = [compute_single_query_metrics(bm25_run.get(qid, []), qrels[qid])["recall@1000"] for qid in high_hedge_qids if qid in qrels]
    dense_r1000 = [compute_single_query_metrics(dense_run.get(qid, []), qrels[qid])["recall@1000"] for qid in high_hedge_qids if qid in qrels]
    fusion_r1000 = [compute_single_query_metrics(fusion_run.get(qid, []), qrels[qid])["recall@1000"] for qid in high_hedge_qids if qid in qrels]
    
    print(f"BM25 NDCG@1000:   {np.mean(bm25_ndcgs):.4f} (Recall@1000: {np.mean(bm25_r1000):.4f})")
    print(f"Dense NDCG@1000:  {np.mean(dense_ndcgs):.4f} (Recall@1000: {np.mean(dense_r1000):.4f})")
    print(f"Fusion NDCG@1000: {np.mean(fusion_ndcgs):.4f} (Recall@1000: {np.mean(fusion_r1000):.4f})")
    
    boot = paired_bootstrap_test(fusion_ndcgs, bm25_ndcgs, num_resamples=5000, seed=42)
    print(f"Fusion vs BM25: Delta={boot['mean_diff']:+.4f}, 95% CI=[{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}], p={boot['p_value']:.4f}")

# Check Phase 1 on Dev (where the original 0.0800 / 0.0737 / 0.1042 came from)
analyze_cohort_for_split(
    "dev",
    "runs/bm25_dev.pkl",
    "runs/dense_dev.pkl",
    "runs/fusion_linear_dev.pkl",
    "data/dev/qrel.txt"
)

# Check Phase 2 on Test
analyze_cohort_for_split(
    "test",
    "runs/bm25_test.pkl",
    "runs/bge_m3_test.pkl",
    "runs/fusion_e4_test.pkl",
    "data/test_qrels.txt"
)

