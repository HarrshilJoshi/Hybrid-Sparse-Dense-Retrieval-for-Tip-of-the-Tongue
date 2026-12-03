"""
Phase 3: Dense Retrieval (E2).
Encodes queries with sentence-transformers/all-MiniLM-L6-v2.
Retrieves top-1000 candidates per query via chunked cosine similarity matrix multiplication across corpus shards.
Saves runs in TREC and pickle formats, evaluates metrics, and compares against E1 BM25.
"""
import json
import pickle
import time
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import evaluate_run, paired_bootstrap_test, write_trec_run

def load_queries(jsonl_path: Path) -> List[Dict]:
    queries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
    return queries

def run_dense_retrieval():
    print("=" * 80)
    print("PHASE 3: DENSE RETRIEVAL (E2) - ALL-MINILM-L6-V2")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device.upper()}")

    # Check that embedding shards exist
    shard_emb_files = sorted(config.EMBEDDINGS_DIR.glob("shard_*_emb.npy"))
    if not shard_emb_files:
        raise FileNotFoundError(f"No embedding shards found in {config.EMBEDDINGS_DIR}! Please run src/encode_corpus.py first.")

    print(f"Found {len(shard_emb_files)} embedding shards in {config.EMBEDDINGS_DIR}.")

    # Load Model
    print(f"Loading query encoder model: {config.DENSE_MODEL_NAME}...")
    model = SentenceTransformer(config.DENSE_MODEL_NAME, device=device)
    model.max_seq_length = config.DENSE_MAX_SEQ_LENGTH

    splits = [
        ("train", config.TRAIN_JSONL, config.TRAIN_QRELS, config.RUNS_DIR / "bm25_train.run"),
        ("dev",   config.DEV_JSONL,   config.DEV_QRELS,   config.RUNS_DIR / "bm25_dev.run"),
        ("test",  config.TEST_JSONL,  config.TEST_QRELS,  config.RUNS_DIR / "bm25_test.run"),
    ]

    all_metrics = {}
    all_runs = {}

    for split, query_path, qrel_path, bm25_run_path in splits:
        print(f"\n>>> Running Dense Retrieval on split: {split.upper()} <<<")
        queries = load_queries(query_path)
        qids = [str(q["id"]) for q in queries]
        query_texts = [f"{(q.get('title') or '').strip()} {(q.get('text') or '').strip()}".strip() for q in queries]
        print(f"Loaded {len(queries)} queries.")

        # Encode queries
        print("Encoding queries...")
        t_q = time.time()
        q_embs_np = model.encode(
            query_texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        q_tensor = torch.tensor(q_embs_np, dtype=torch.float32)  # [num_queries, 384]
        print(f"Queries encoded in {time.time() - t_q:.2f}s. Shape: {q_tensor.shape}")

        # Accumulator for top candidates across shards
        # qid -> list of (doc_id, score)
        candidate_pool: Dict[str, List[Tuple[str, float]]] = {qid: [] for qid in qids}

        print("Searching across corpus shards via chunked matrix multiplication...")
        t_search = time.time()
        for shard_file in shard_emb_files:
            shard_prefix = shard_file.name.replace("_emb.npy", "")
            ids_file = config.EMBEDDINGS_DIR / f"{shard_prefix}_docids.json"
            if not ids_file.exists():
                raise FileNotFoundError(f"Missing docids file for shard: {ids_file}")

            with open(ids_file, "r", encoding="utf-8") as f:
                shard_docids = json.load(f)

            # Load float16 shard embeddings and convert to float32 tensor
            shard_embs_np = np.load(shard_file)
            shard_tensor = torch.tensor(shard_embs_np, dtype=torch.float32)  # [num_docs_in_shard, 384]

            # Matrix multiplication: [num_queries, num_docs_in_shard]
            scores_matrix = torch.matmul(q_tensor, shard_tensor.T)

            # Top-k within shard
            k_shard = min(config.TOP_K_RETRIEVAL, shard_tensor.shape[0])
            top_scores, top_indices = torch.topk(scores_matrix, k=k_shard, dim=1)

            top_scores_np = top_scores.numpy()
            top_indices_np = top_indices.numpy()

            for q_idx, qid in enumerate(qids):
                for rank_idx in range(k_shard):
                    doc_idx = top_indices_np[q_idx, rank_idx]
                    doc_id = shard_docids[doc_idx]
                    score = float(top_scores_np[q_idx, rank_idx])
                    candidate_pool[qid].append((doc_id, score))

        print(f"Search across all shards completed in {time.time() - t_search:.2f}s.")

        # Consolidate top-1000 per query across all shards
        final_run_dict: Dict[str, List[Tuple[str, float]]] = {}
        for qid in qids:
            candidates = candidate_pool[qid]
            candidates.sort(key=lambda x: x[1], reverse=True)
            # Deduplicate just in case
            seen = set()
            deduped = []
            for d, s in candidates:
                if d not in seen:
                    seen.add(d)
                    deduped.append((d, s))
                if len(deduped) >= config.TOP_K_RETRIEVAL:
                    break
            final_run_dict[qid] = deduped

        all_runs[split] = final_run_dict

        # Save TREC format run
        trec_out = config.RUNS_DIR / f"dense_{split}.run"
        write_trec_run(final_run_dict, trec_out, run_name=f"dense_minilm_{split}")
        print(f"Saved TREC run: {trec_out}")

        # Save pickle format run
        pkl_out = config.RUNS_DIR / f"dense_{split}.pkl"
        with open(pkl_out, "wb") as f:
            pickle.dump(final_run_dict, f)
        print(f"Saved pickle run: {pkl_out}")

        # Evaluate against qrels
        means, per_q, eval_qids = evaluate_run(final_run_dict, qrel_path, max_k=config.TOP_K_RETRIEVAL)
        all_metrics[split] = means
        print(f"\n[METRICS: E2 DENSE - {split.upper()}]")
        print(f"  NDCG@1000:   {means['ndcg@1000']:.4f}")
        print(f"  MRR@1000:    {means['mrr@1000']:.4f}")
        print(f"  Recall@1000: {means['recall@1000']:.4f}")
        print(f"  Recall@100:  {means['recall@100']:.4f}")
        print(f"  Success@10:  {means['success@10']:.4f}")

        # Compare with E1 BM25
        if bm25_run_path.exists():
            bm25_means, bm25_per_q, _ = evaluate_run(bm25_run_path, qrel_path, max_k=config.TOP_K_RETRIEVAL)
            print(f"\n[COMPARISON: BM25 (E1) vs DENSE (E2) - {split.upper()}]")
            print(f"  Recall@100:  BM25 = {bm25_means['recall@100']:.4f} | Dense = {means['recall@100']:.4f} | Diff = {means['recall@100'] - bm25_means['recall@100']:+.4f}")
            print(f"  Recall@1000: BM25 = {bm25_means['recall@1000']:.4f} | Dense = {means['recall@1000']:.4f} | Diff = {means['recall@1000'] - bm25_means['recall@1000']:+.4f}")
            print(f"  NDCG@1000:   BM25 = {bm25_means['ndcg@1000']:.4f} | Dense = {means['ndcg@1000']:.4f} | Diff = {means['ndcg@1000'] - bm25_means['ndcg@1000']:+.4f}")

            boot = paired_bootstrap_test(per_q["ndcg@1000"], bm25_per_q["ndcg@1000"], num_resamples=10000, seed=config.RANDOM_SEED)
            print(f"  Paired Bootstrap Test (Dense - BM25 on NDCG@1000):")
            print(f"    Mean Diff: {boot['mean_diff']:+.4f}, 95% CI: [{boot['ci_lower']:+.4f}, {boot['ci_upper']:+.4f}], p={boot['p_value']:.4f}")

    metrics_file = config.RESULTS_DIR / "dense_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved metrics summary to {metrics_file}")
    print("=" * 80)
    print("PHASE 3 DENSE RETRIEVAL COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_dense_retrieval()
