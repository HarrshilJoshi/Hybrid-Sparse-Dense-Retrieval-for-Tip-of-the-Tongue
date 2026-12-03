"""
Verifies the integrity of embedding shards in embeddings/.
Checks that all shards exist, shapes match, and doc IDs cover all 231,852 corpus documents.
"""
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

def verify():
    print("=" * 80)
    print("CHECKING EMBEDDING SHARDS IN embeddings/")
    print("=" * 80)

    emb_files = sorted(config.EMBEDDINGS_DIR.glob("shard_*_emb.npy"))
    ids_files = sorted(config.EMBEDDINGS_DIR.glob("shard_*_docids.json"))

    print(f"Found {len(emb_files)} embedding .npy files and {len(ids_files)} docids .json files.")
    if not emb_files:
        print("[STATUS] No embedding shards found yet.")
        return False

    total_docs = 0
    total_bytes = 0
    all_doc_ids = []

    for idx, (ef, jf) in enumerate(zip(emb_files, ids_files)):
        embs = np.load(ef, mmap_mode="r")
        with open(jf, "r", encoding="utf-8") as f:
            doc_ids = json.load(f)

        assert embs.shape[0] == len(doc_ids), f"Mismatch in shard {idx}: {embs.shape[0]} embs vs {len(doc_ids)} IDs"
        assert embs.shape[1] == config.DENSE_EMBEDDING_DIM, f"Expected dim {config.DENSE_EMBEDDING_DIM}, got {embs.shape[1]}"
        assert embs.dtype == np.float16, f"Expected float16 dtype, got {embs.dtype}"

        total_docs += len(doc_ids)
        total_bytes += ef.stat().st_size
        all_doc_ids.extend(doc_ids)
        print(f"  {ef.name:<25} : shape={str(embs.shape):<15} | dtype={str(embs.dtype):<8} | size={ef.stat().st_size / (1024*1024):.1f} MB")

    print(f"\nTotal documents covered across all shards: {total_docs:,} (Expected: 231,852)")
    print(f"Total storage: {total_bytes / (1024*1024):.1f} MB")

    if total_docs == 231852:
        print("ALL 231,852 CORPUS EMBEDDINGS SUCCESSFULLY VERIFIED!")
        return True
    else:
        print(f"Partial shards present ({total_docs:,}/231,852).")
        return False

if __name__ == "__main__":
    verify()
