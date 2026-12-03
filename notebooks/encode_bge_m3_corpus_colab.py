"""
BGE-M3 Full Corpus Passage Encoder for Google Colab / Kaggle / Cloud GPU.
Encodes the full 231,852 Wikipedia articles (839,893 passages) using BAAI/bge-m3 in FP16.

Passage chunking specification:
- 200-word sliding window
- 50-word overlap
- Article title prepended to each passage text: "{title}. {passage_chunk}"
- Model max_seq_length: 512
- Output: Resumable float16 shards of 50,000 passages each

Usage in Colab/Kaggle:
  python encode_bge_m3_corpus_colab.py
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

CORPUS_URL = "https://surfdrive.surf.nl/files/index.php/s/sWLysSXtFRLz8R1/download"
MODEL_NAME = "BAAI/bge-m3"
WORD_SIZE = 200
OVERLAP = 50
STEP = max(1, WORD_SIZE - OVERLAP)  # 150 words
MAX_SEQ_LENGTH = 512
SHARD_SIZE = 50000  # 50,000 passages per shard (~102 MB FP16 per shard)
OUTPUT_DIR = Path("bge_m3_shards")


def chunk_text_by_words(text: str, word_size: int = 200, overlap: int = 50) -> List[str]:
    """Splits input text into overlapping word windows."""
    if not text or not text.strip():
        return []
    words = text.strip().split()
    if len(words) <= word_size:
        return [" ".join(words)]

    step = max(1, word_size - overlap)
    chunks = []
    for i in range(0, len(words), step):
        chunk_words = words[i : i + word_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if i + word_size >= len(words):
            break
    return chunks


def create_article_passages(doc_id: str, title: str, text: str) -> List[Dict[str, Any]]:
    """Generates passage dictionaries with title prepended."""
    chunks = chunk_text_by_words(text, word_size=WORD_SIZE, overlap=OVERLAP)
    if not chunks:
        chunks = [title if title else ""]
    passages = []
    for idx, chunk in enumerate(chunks):
        p_text = f"{title}. {chunk}".strip() if title else chunk
        passages.append({
            "passage_id": f"{doc_id}_p{idx}",
            "doc_id": str(doc_id),
            "title": title,
            "text": p_text
        })
    return passages


def check_environment():
    print("=" * 80)
    print("BGE-M3 PASSAGE-LEVEL FULL CORPUS ENCODER (FP16)")
    print("=" * 80)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device.upper()}")
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        batch_size = 128 if vram_gb >= 24 else (64 if vram_gb >= 12 else 32)
    else:
        print("[WARNING] Running on CPU. GPU is strongly recommended.")
        batch_size = 32
    print(f"Selected Batch Size: {batch_size}")
    return device, batch_size


def ensure_corpus():
    corpus_file = Path("corpus.jsonl")
    if not corpus_file.exists():
        zip_file = Path("corpus.jsonl.zip")
        if not zip_file.exists():
            print(f"Downloading corpus from {CORPUS_URL}...")
            os.system(f"curl -L -o corpus.jsonl.zip '{CORPUS_URL}'")
        print("Extracting corpus.jsonl.zip...")
        os.system("unzip -o corpus.jsonl.zip")
    if not corpus_file.exists():
        raise FileNotFoundError("corpus.jsonl could not be located or downloaded.")
    print("Corpus verified: corpus.jsonl")


def main():
    device, batch_size = check_environment()
    ensure_corpus()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading model '{MODEL_NAME}' in FP16...")
    t0_load = time.time()
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    if device == "cuda":
        model.half()  # Convert weights to FP16 for speed and memory efficiency
    print(f"Model loaded in {time.time()-t0_load:.1f}s with max_seq_length={model.max_seq_length}.")

    print("\nReading corpus and encoding passages into resumable shards...")
    current_texts = []
    current_meta = []
    shard_idx = 0
    total_docs = 0
    total_passages = 0
    t_start = time.time()

    def flush_shard(idx: int, texts: List[str], meta: List[Dict[str, Any]]):
        emb_path = OUTPUT_DIR / f"shard_{idx:03d}_emb.npy"
        meta_path = OUTPUT_DIR / f"shard_{idx:03d}_meta.json"

        if emb_path.exists() and meta_path.exists():
            print(f"[RESUME] Shard {idx:03d} already exists ({len(meta):,} passages). Skipping.")
            return

        print(f"[ENCODE] Shard {idx:03d}: Encoding {len(texts):,} passages with batch_size={batch_size}...")
        t_shard = time.time()
        embs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        ).astype(np.float16)

        np.save(str(emb_path), embs)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        rate = len(texts) / max(time.time() - t_shard, 0.001)
        print(f"[SAVED] Shard {idx:03d} -> {emb_path.name} ({rate:.1f} pass/s, {time.time()-t_shard:.1f}s)")

    with open("corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            total_docs += 1
            doc_id = str(item["doc_id"])
            title = (item.get("page_title") or "").strip()
            text = (item.get("text") or "").strip()

            passages = create_article_passages(doc_id, title, text)
            for p in passages:
                current_texts.append(p["text"])
                current_meta.append({
                    "passage_id": p["passage_id"],
                    "doc_id": p["doc_id"],
                    "title": p["title"]
                })
                total_passages += 1

                if len(current_texts) >= SHARD_SIZE:
                    flush_shard(shard_idx, current_texts, current_meta)
                    current_texts = []
                    current_meta = []
                    shard_idx += 1

    # Final shard
    if current_texts:
        flush_shard(shard_idx, current_texts, current_meta)
        shard_idx += 1

    total_time = time.time() - t_start
    print("\n" + "=" * 80)
    print("ENCODING COMPLETE")
    print(f"Total documents: {total_docs:,}")
    print(f"Total passages:  {total_passages:,}")
    print(f"Total shards:    {shard_idx}")
    print(f"Total runtime:   {total_time/60.0:.2f} minutes")
    print(f"Average speed:   {total_passages/max(total_time, 1):.1f} passages/sec")
    print("=" * 80)

    # Create zip archive for convenient download
    zip_target = "bge_m3_passage_shards_fp16.zip"
    print(f"Compressing shards into {zip_target}...")
    os.system(f"zip -r {zip_target} {OUTPUT_DIR}")
    print(f"Done! Download {zip_target} and unpack into local project index/bge_m3_shards/.")


if __name__ == "__main__":
    main()

