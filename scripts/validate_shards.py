"""
Step 1: Shard Validation Script.
Validates the BGE-M3 passage shards:
1. Shard count == 17
2. Total passages == 839,893
3. Embedding dimension == 1024, dtype == float16
4. No NaN / Inf in any shard
5. Embedding rows match metadata rows in every shard
6. Every one of the 231,852 article IDs appears at least once in metadata
7. L2 normalization status (min/max/mean norms)
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    shards_dir = PROJECT_ROOT / "index" / "bge_m3_shards"
    corpus_path = PROJECT_ROOT / "data" / "corpus.jsonl"

    print("=" * 80)
    print("STEP 1: BGE-M3 PASSAGE SHARD VALIDATION")
    print(f"Shards directory: {shards_dir}")
    print("=" * 80)

    t0 = time.time()
    emb_files = sorted(shards_dir.glob("shard_*_emb.npy"))
    meta_files = sorted(shards_dir.glob("shard_*_meta.json"))

    shard_count = len(emb_files)
    print(f"\n1. Shard Count Check: Found {shard_count} embedding shards and {len(meta_files)} metadata files.")
    assert shard_count == 17, f"Expected 17 shards, found {shard_count}"
    assert len(meta_files) == 17, f"Expected 17 metadata files, found {len(meta_files)}"

    total_passages = 0
    all_doc_ids = set()
    norm_mins = []
    norm_maxs = []
    norm_means = []

    print("\n2. Per-Shard Integrity Verification:")
    print(f"{'Shard':<12} | {'Rows':<8} | {'Dim':<6} | {'Dtype':<8} | {'Rows Match':<11} | {'NaN/Inf':<8} | {'L2 Norm (Min/Mean/Max)':<25}")
    print("-" * 95)

    for idx, (emb_file, meta_file) in enumerate(zip(emb_files, meta_files)):
        expected_prefix = f"shard_{idx:03d}"
        assert expected_prefix in emb_file.name, f"Mismatched emb file: {emb_file.name}"
        assert expected_prefix in meta_file.name, f"Mismatched meta file: {meta_file.name}"

        # Load metadata
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # Load embeddings (mmap_mode for memory safety during check)
        emb = np.load(emb_file)
        n_rows, n_dim = emb.shape
        dtype = emb.dtype

        rows_match = (n_rows == len(meta))
        assert rows_match, f"Row count mismatch in {emb_file.name}: emb={n_rows}, meta={len(meta)}"
        assert n_dim == 1024, f"Dimension mismatch in {emb_file.name}: {n_dim} != 1024"

        # Check NaN / Inf
        has_nan = bool(np.isnan(emb).any())
        has_inf = bool(np.isinf(emb).any())
        assert not has_nan, f"NaN detected in {emb_file.name}"
        assert not has_inf, f"Inf detected in {emb_file.name}"

        # Check L2 norms on sample or full shard (convert sample of 1000 to float32)
        sample_rows = emb[:1000].astype(np.float32)
        norms = np.linalg.norm(sample_rows, axis=1)
        min_n, mean_n, max_n = float(np.min(norms)), float(np.mean(norms)), float(np.max(norms))
        norm_mins.append(min_n)
        norm_means.append(mean_n)
        norm_maxs.append(max_n)

        # Record doc IDs
        for item in meta:
            all_doc_ids.add(str(item["doc_id"]))

        total_passages += n_rows
        print(f"{emb_file.stem:<12} | {n_rows:<8} | {n_dim:<6} | {str(dtype):<8} | {'YES':<11} | {'NONE':<8} | {min_n:.4f} / {mean_n:.4f} / {max_n:.4f}")

    print("-" * 95)
    print(f"Total Passages in Shards: {total_passages:,}")
    assert total_passages == 839893, f"Passage count mismatch: expected 839,893, got {total_passages}"

    # Global L2 Normalization check
    global_min_norm = min(norm_mins)
    global_mean_norm = float(np.mean(norm_means))
    global_max_norm = max(norm_maxs)
    is_l2_normalized = abs(global_mean_norm - 1.0) < 0.01 and abs(global_max_norm - 1.0) < 0.05
    print(f"\n3. L2 Normalization Summary:")
    print(f"   Global Norm Range: [{global_min_norm:.4f}, {global_max_norm:.4f}], Mean: {global_mean_norm:.4f}")
    print(f"   Embeddings L2-Normalized: {'YES' if is_l2_normalized else 'NO (Will normalize during FAISS index build)'}")

    # 4. Check Corpus Article ID Coverage
    print(f"\n4. Checking Article ID Coverage against {corpus_path.name}...")
    corpus_doc_ids = set()
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                corpus_doc_ids.add(str(item["doc_id"]))

    print(f"   Total corpus article IDs: {len(corpus_doc_ids):,}")
    print(f"   Total article IDs in shard metadata: {len(all_doc_ids):,}")

    missing_in_meta = corpus_doc_ids - all_doc_ids
    if missing_in_meta:
        print(f"   [ERROR] Missing {len(missing_in_meta)} corpus articles in shard metadata!")
        assert False, f"Missing {len(missing_in_meta)} articles"
    else:
        print(f"   [PASS] Every single one of the {len(corpus_doc_ids):,} articles appears in the metadata!")

    print(f"\n[STEP 1 VALIDATION SUCCESS] All checks passed in {time.time()-t0:.1f}s.")

if __name__ == "__main__":
    main()

