"""
Benchmark throughput of sentence-transformers/all-MiniLM-L6-v2 on 1,000 docs.
Measures docs/sec and estimates total encoding time for 231,852 docs.
"""
import json
import time
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

import torch
from sentence_transformers import SentenceTransformer

def main():
    print("=" * 80)
    print("PHASE 3: DENSE RETRIEVAL ENCODING BENCHMARK (1,000 DOCS)")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_threads = torch.get_num_threads()
    print(f"Device: {device.upper()}")
    print(f"PyTorch CPU Threads: {num_threads}")
    print(f"Model: {config.DENSE_MODEL_NAME}")
    print(f"Max Seq Length: {config.DENSE_MAX_SEQ_LENGTH}")
    print(f"Doc Max Chars: {config.DENSE_DOC_MAX_CHARS}")

    print("\nLoading model...")
    t0 = time.time()
    model = SentenceTransformer(config.DENSE_MODEL_NAME, device=device)
    model.max_seq_length = config.DENSE_MAX_SEQ_LENGTH
    print(f"Model loaded in {time.time() - t0:.2f}s")

    print("\nReading first 1,000 documents from corpus...")
    docs = []
    with open(config.CORPUS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            title = (item.get("page_title") or "").strip()
            text = (item.get("text") or "").strip()[:config.DENSE_DOC_MAX_CHARS]
            doc_str = f"{title}. {text}"
            docs.append(doc_str)
            if len(docs) >= 1000:
                break

    print(f"Loaded {len(docs)} documents.")

    # Warmup
    print("\nWarmup (batch of 16)...")
    _ = model.encode(docs[:16], batch_size=16, normalize_embeddings=True, show_progress_bar=False)

    # Benchmark with batch size 128
    batch_size = config.DENSE_BATCH_SIZE
    print(f"\nBenchmarking encoding of 1,000 docs (batch_size={batch_size})...")
    start_time = time.time()
    embeddings = model.encode(
        docs,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    elapsed = time.time() - start_time
    throughput = len(docs) / elapsed
    total_docs = 231852
    estimated_total_sec = total_docs / throughput
    estimated_total_min = estimated_total_sec / 60.0
    estimated_total_hours = estimated_total_sec / 3600.0

    print(f"\n[BENCHMARK RESULTS]")
    print(f"  Elapsed time for 1,000 docs: {elapsed:.2f} seconds")
    print(f"  Throughput:                  {throughput:.1f} docs/second")
    print(f"  Embedding shape:             {embeddings.shape}")
    print(f"  Estimated time for 231,852 docs:")
    print(f"    Seconds: {estimated_total_sec:.1f}s")
    print(f"    Minutes: {estimated_total_min:.1f} min")
    print(f"    Hours:   {estimated_total_hours:.2f} hours")

    # Also test cost reduction option (max_seq_length 128, 600 chars)
    print("\n--- Testing Reduced-Cost Configuration (max_seq_length=128, 600 chars) ---")
    model_reduced = SentenceTransformer(config.DENSE_MODEL_NAME, device=device)
    model_reduced.max_seq_length = 128
    docs_reduced = [d[:600] for d in docs]
    start_time_red = time.time()
    _ = model_reduced.encode(
        docs_reduced,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True
    )
    elapsed_red = time.time() - start_time_red
    throughput_red = len(docs) / elapsed_red
    est_red_hours = (total_docs / throughput_red) / 3600.0
    print(f"  Elapsed time (reduced):      {elapsed_red:.2f} seconds")
    print(f"  Throughput (reduced):        {throughput_red:.1f} docs/second")
    print(f"  Estimated total (reduced):   {est_red_hours:.2f} hours")

    return {
        "device": device,
        "elapsed_1000": elapsed,
        "throughput": throughput,
        "estimated_hours": estimated_total_hours,
        "throughput_reduced": throughput_red,
        "estimated_hours_reduced": est_red_hours
    }

if __name__ == "__main__":
    main()
