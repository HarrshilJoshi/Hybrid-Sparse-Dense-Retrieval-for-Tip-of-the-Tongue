"""
Corpus encoding script for Phase 3 Dense Retrieval (E2).
Encodes corpus.jsonl in shards of 25,000 documents using sentence-transformers/all-MiniLM-L6-v2.
Stores normalized embeddings in float16 to save space and enable checkpointed resumable encoding.
"""
import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

def encode_corpus(
    shard_size: int = 25000,
    max_seq_length: int = config.DENSE_MAX_SEQ_LENGTH,
    max_chars: int = config.DENSE_DOC_MAX_CHARS,
    batch_size: int = config.DENSE_BATCH_SIZE
):
    print("=" * 80)
    print("PHASE 3: CORPUS DENSE ENCODING")
    print(f"Model: {config.DENSE_MODEL_NAME}")
    print(f"Max Seq Length: {max_seq_length} | Doc Max Chars: {max_chars}")
    print(f"Shard Size: {shard_size:,} docs | Batch Size: {batch_size}")
    print(f"Output Directory: {config.EMBEDDINGS_DIR}")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using compute device: {device.upper()}")
    if device == "cpu":
        print(f"PyTorch CPU threads: {torch.get_num_threads()}")

    print("Loading model...")
    model = SentenceTransformer(config.DENSE_MODEL_NAME, device=device)
    model.max_seq_length = max_seq_length

    # Ensure embeddings directory exists
    config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    metadata_path = config.EMBEDDINGS_DIR / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}

    metadata.update({
        "model_name": config.DENSE_MODEL_NAME,
        "max_seq_length": max_seq_length,
        "max_chars": max_chars,
        "embedding_dim": config.DENSE_EMBEDDING_DIM,
        "dtype": "float16",
        "shard_size": shard_size
    })

    current_shard_docs = []
    current_shard_ids = []
    shard_idx = 0
    total_docs_seen = 0
    t0_all = time.time()

    def process_shard(idx, docs, ids):
        emb_file = config.EMBEDDINGS_DIR / f"shard_{idx:02d}_emb.npy"
        ids_file = config.EMBEDDINGS_DIR / f"shard_{idx:02d}_docids.json"

        if emb_file.exists() and ids_file.exists():
            print(f"[CHECKPOINT] Shard {idx:02d} already exists on disk ({emb_file.name}). Skipping.")
            return

        print(f"\n[ENCODE] Encoding Shard {idx:02d} ({len(docs):,} documents)...")
        t_shard = time.time()
        embs = model.encode(
            docs,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        ).astype(np.float16)

        np.save(emb_file, embs)
        with open(ids_file, "w", encoding="utf-8") as f:
            json.dump(ids, f)

        elapsed = time.time() - t_shard
        speed = len(docs) / elapsed
        print(f"[SAVED] Shard {idx:02d} saved to {emb_file.name} in {elapsed:.1f}s ({speed:.1f} docs/sec).")

    print(f"\nStreaming corpus from {config.CORPUS_JSONL}...")
    with open(config.CORPUS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total_docs_seen += 1
            item = json.loads(line)
            doc_id = str(item["doc_id"])
            title = (item.get("page_title") or "").strip()
            text = (item.get("text") or "").strip()[:max_chars]
            doc_text = f"{title}. {text}"

            current_shard_docs.append(doc_text)
            current_shard_ids.append(doc_id)

            if len(current_shard_docs) >= shard_size:
                process_shard(shard_idx, current_shard_docs, current_shard_ids)
                current_shard_docs = []
                current_shard_ids = []
                shard_idx += 1

    # Final remaining shard
    if current_shard_docs:
        process_shard(shard_idx, current_shard_docs, current_shard_ids)
        shard_idx += 1

    metadata["total_shards"] = shard_idx
    metadata["total_documents"] = total_docs_seen
    metadata["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    total_time_min = (time.time() - t0_all) / 60.0
    print(f"\n{'=' * 80}")
    print(f"ENCODING COMPLETE: {total_docs_seen:,} documents across {shard_idx} shards in {total_time_min:.1f} minutes.")
    print(f"{'=' * 80}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard_size", type=int, default=25000)
    parser.add_argument("--max_seq_length", type=int, default=config.DENSE_MAX_SEQ_LENGTH)
    parser.add_argument("--max_chars", type=int, default=config.DENSE_DOC_MAX_CHARS)
    parser.add_argument("--batch_size", type=int, default=config.DENSE_BATCH_SIZE)
    args = parser.parse_args()

    encode_corpus(
        shard_size=args.shard_size,
        max_seq_length=args.max_seq_length,
        max_chars=args.max_chars,
        batch_size=args.batch_size
    )
