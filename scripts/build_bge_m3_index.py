"""
Builds BGE-M3 passage-level index with FAISS.
Extracts overlapping passages (~200 words, 50-word overlap), attaches title metadata,
encodes in batches using BAAI/bge-m3, and builds FAISS flat inner-product index.
"""
import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from retrievers.bge_m3_retriever import BGEM3PassageRetriever

def main():
    parser = argparse.ArgumentParser(description="Build BGE-M3 Passage FAISS Index")
    parser.add_argument("--from_shards", type=str, default=None, help="Directory containing downloaded shard_*_emb.npy and shard_*_meta.json files")
    parser.add_argument("--max_docs", type=int, default=None, help="Max docs to index (for testing)")
    parser.add_argument("--candidate_only", action="store_true", help="Index only union of top candidate docs across queries (NO QRELS INJECTED)")
    parser.add_argument("--top_candidates", type=int, default=15, help="Top candidates per query from BM25/dense to index")
    parser.add_argument("--splits", nargs="+", default=["train", "dev", "test"], help="Splits to gather candidates from")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for embedding")
    parser.add_argument("--word_size", type=int, default=200, help="Passage word size")
    parser.add_argument("--overlap", type=int, default=50, help="Passage word overlap")
    parser.add_argument("--max_passages_per_doc", type=int, default=None, help="Max passages per document (None for all passages)")
    parser.add_argument("--quantize", action="store_true", help="Use INT8 dynamic quantization for CPU speedup")
    args = parser.parse_args()

    cfg = get_config()
    retriever = BGEM3PassageRetriever(
        passage_word_size=args.word_size,
        passage_word_overlap=args.overlap,
        max_passages_per_doc=args.max_passages_per_doc,
        batch_size=args.batch_size,
        quantize=args.quantize
    )

    t0 = time.time()

    # PRIMARY PATH: Build FAISS index from precomputed GPU shards
    if args.from_shards:
        shards_path = Path(args.from_shards)
        retriever.build_index_from_shards(shards_path)
        print(f"\n[COMPLETE] BGE-M3 Passage FAISS Index assembled from shards in {time.time()-t0:.1f}s.")
        return

    # Corpus indexing path
    corpus_path = Path(cfg["paths"]["corpus_jsonl"])
    candidate_ids = None

    if args.candidate_only:
        print(f"[INDEX] Collecting candidate doc IDs (top-{args.top_candidates}) purely from BM25 and MiniLM (NO QRELS INJECTED)...")
        candidate_ids = set()
        runs_dir = Path(cfg["paths"]["runs_dir"])
        for split in args.splits:
            for ret in ["bm25", "dense"]:
                pkl_file = runs_dir / f"{ret}_{split}.pkl"
                if pkl_file.exists():
                    with open(pkl_file, "rb") as f:
                        run_dict = pickle.load(f)
                        for qid, doc_list in run_dict.items():
                            candidate_ids.update([d for d, _ in doc_list[:args.top_candidates]])

        print(f"[INDEX] Collected {len(candidate_ids):,} unique unsupervised candidate documents for targeted indexing.")

    retriever.build_index(
        corpus_jsonl_path=corpus_path,
        max_docs=args.max_docs,
        candidate_doc_ids=candidate_ids
    )
    print(f"\n[COMPLETE] BGE-M3 Passage FAISS Index build finished in {time.time()-t0:.1f}s.")

if __name__ == "__main__":
    main()

