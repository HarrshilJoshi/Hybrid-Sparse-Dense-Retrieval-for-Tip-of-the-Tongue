import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from configs.config_loader import get_config
from retrievers.base import BaseRetriever
from retrievers.passage_chunker import create_article_passages
from retrievers.pooling import aggregate_passages_to_articles

class BGEM3PassageRetriever(BaseRetriever):
    """
    Passage-level dense retriever using BAAI/bge-m3 with FAISS IndexFlatIP.
    Supports overlapping passage chunking and score pooling (MAX and mean-of-top-2).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        index_dir: Optional[Union[str, Path]] = None,
        passage_word_size: int = 200,
        passage_word_overlap: int = 50,
        prepend_title: bool = True,
        max_passages_per_doc: Optional[int] = 8,
        batch_size: int = 32,
        aggregation: Literal["max", "mean_top2"] = "max",
        device: Optional[str] = None,
        quantize: Optional[bool] = None
    ):
        cfg = get_config()
        self.model_name = model_name or cfg["bge_m3"]["model_name"]
        self.index_dir = Path(index_dir or cfg["paths"]["bge_m3_index_dir"])
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.passage_word_size = passage_word_size or cfg["bge_m3"]["passage_word_size"]
        self.passage_word_overlap = passage_word_overlap or cfg["bge_m3"]["passage_word_overlap"]
        self.prepend_title = prepend_title if prepend_title is not None else cfg["bge_m3"]["prepend_title"]
        self.max_passages_per_doc = max_passages_per_doc or cfg["bge_m3"].get("max_passages_per_doc", 2)
        self.batch_size = batch_size or cfg["bge_m3"]["batch_size"]
        self.aggregation = aggregation or cfg["bge_m3"]["aggregation"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.quantize = quantize if quantize is not None else cfg["bge_m3"].get("quantize", False)

        self.faiss_index_path = self.index_dir / "passage_index.faiss"
        self.metadata_path = self.index_dir / "passage_metadata.json"

        self._model = None
        self._faiss_index = None
        self._passage_metadata = None  # List of dicts or dict of id -> doc_id

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            if self.device == "cpu":
                torch.set_num_threads(16)
            print(f"[BGE-M3] Loading model '{self.model_name}' on {self.device} (threads={torch.get_num_threads()})...")
            model = SentenceTransformer(self.model_name, device=self.device)
            model.max_seq_length = 256
            if self.quantize and self.device == "cpu":
                print("[BGE-M3] Applying INT8 dynamic quantization for CPU acceleration...")
                model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            self._model = model
        return self._model

    @property
    def faiss_index(self) -> faiss.Index:
        if self._faiss_index is None:
            if not self.faiss_index_path.exists():
                raise FileNotFoundError(f"FAISS index not found at {self.faiss_index_path}. Build index first.")
            print(f"[BGE-M3] Reading FAISS index from {self.faiss_index_path}...")
            self._faiss_index = faiss.read_index(str(self.faiss_index_path))
        return self._faiss_index

    @property
    def passage_metadata(self) -> List[Dict[str, Any]]:
        if self._passage_metadata is None:
            if not self.metadata_path.exists():
                raise FileNotFoundError(f"Metadata file not found at {self.metadata_path}. Build index first.")
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self._passage_metadata = json.load(f)
        return self._passage_metadata

    def build_index(
        self,
        corpus_jsonl_path: Path,
        max_docs: Optional[int] = None,
        shard_size: int = 50000,
        candidate_doc_ids: Optional[set] = None
    ) -> None:
        """
        Extracts passages from corpus, encodes with BGE-M3 in batches, and builds FAISS index.
        """
        print("=" * 80)
        print("BUILDING BGE-M3 PASSAGE FAISS INDEX")
        print(f"Corpus: {corpus_jsonl_path}")
        print(f"Passage word size: {self.passage_word_size}, overlap: {self.passage_word_overlap}")
        print(f"Max passages per doc: {self.max_passages_per_doc}")
        print(f"Index target: {self.faiss_index_path}")
        print("=" * 80)

        passages_text: List[str] = []
        passages_meta: List[Dict[str, Any]] = []

        total_docs = 0
        t0 = time.time()

        with open(corpus_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                doc = json.loads(line)
                doc_id = str(doc["doc_id"])
                
                # If restricting to candidate set (e.g. for targeted evaluation)
                if candidate_doc_ids is not None and doc_id not in candidate_doc_ids:
                    continue

                total_docs += 1
                if max_docs and total_docs > max_docs:
                    break

                title = doc.get("page_title", "")
                text = doc.get("text", "")

                doc_passages = create_article_passages(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    word_size=self.passage_word_size,
                    overlap=self.passage_word_overlap,
                    prepend_title=self.prepend_title,
                    max_passages=self.max_passages_per_doc
                )

                for p in doc_passages:
                    passages_text.append(p["text"])
                    passages_meta.append({
                        "passage_id": p["passage_id"],
                        "doc_id": p["doc_id"],
                        "title": p["title"]
                    })

                if total_docs % 25000 == 0:
                    print(f"  Processed {total_docs:,} documents -> {len(passages_text):,} passages extracted...")

        print(f"Extracted {len(passages_text):,} total passages from {total_docs:,} documents in {time.time()-t0:.1f}s.")

        # Batch encode passages
        t_enc = time.time()
        print(f"Encoding {len(passages_text):,} passages with batch_size={self.batch_size}...")
        embeddings = self.model.encode(
            passages_text,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        ).astype(np.float32)

        print(f"Encoding completed in {time.time()-t_enc:.1f}s. Embedding shape: {embeddings.shape}")

        # Build Flat Inner Product FAISS Index
        dim = embeddings.shape[1]
        print(f"Building FAISS IndexFlatIP (dim={dim})...")
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        print(f"Index created with {index.ntotal:,} vectors.")

        # Save FAISS index
        faiss.write_index(index, str(self.faiss_index_path))
        print(f"Saved FAISS index to {self.faiss_index_path}")

        # Save metadata
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(passages_meta, f)
        print(f"Saved passage metadata to {self.metadata_path}")

        self._faiss_index = index
        self._passage_metadata = passages_meta

    def build_index_from_shards(self, shards_dir: Union[str, Path]) -> None:
        """
        Builds FAISS IndexFlatIP index and merges metadata from precomputed shard files
        (e.g. generated by Google Colab / Kaggle).
        """
        shards_dir = Path(shards_dir)
        emb_files = sorted(shards_dir.glob("shard_*_emb.npy"))
        if not emb_files:
            raise FileNotFoundError(f"No shard_*_emb.npy files found in {shards_dir}")

        print("=" * 80)
        print("ASSEMBLING BGE-M3 PASSAGE FAISS INDEX FROM SHARDS")
        print(f"Shards directory: {shards_dir}")
        print(f"Found {len(emb_files)} shard files.")
        print(f"Target index: {self.faiss_index_path}")
        print("=" * 80)

        all_meta: List[Dict[str, Any]] = []
        index: Optional[faiss.IndexFlatIP] = None
        total_passages = 0
        t0 = time.time()

        for idx, emb_file in enumerate(emb_files):
            t_shard = time.time()
            meta_file = emb_file.parent / emb_file.name.replace("_emb.npy", "_meta.json")
            if not meta_file.exists():
                raise FileNotFoundError(f"Metadata file missing for shard: {meta_file}")

            with open(meta_file, "r", encoding="utf-8") as f:
                shard_meta = json.load(f)

            shard_embs = np.load(emb_file).astype(np.float32)
            if index is None:
                dim = shard_embs.shape[1]
                index = faiss.IndexFlatIP(dim)

            # Normalize for cosine similarity inner product search
            faiss.normalize_L2(shard_embs)
            index.add(shard_embs)
            all_meta.extend(shard_meta)
            total_passages += len(shard_meta)
            print(f"  [Shard {idx+1}/{len(emb_files)}] Added {len(shard_meta):,} passages (Total: {total_passages:,}) in {time.time()-t_shard:.1f}s")

        # Save FAISS index
        print(f"Writing FAISS index ({index.ntotal:,} vectors)...")
        faiss.write_index(index, str(self.faiss_index_path))

        # Save metadata
        print(f"Writing passage metadata ({len(all_meta):,} entries)...")
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_meta, f)

        print(f"FAISS index build from shards complete in {time.time()-t0:.1f}s.")
        self._faiss_index = index
        self._passage_metadata = all_meta

    def retrieve(
        self,
        query: str,
        top_k: int = 1000,
        top_passages: int = 1000
    ) -> List[Tuple[str, float]]:
        batch_res = self.retrieve_batch([{"id": "0", "text": query}], top_k=top_k, top_passages=top_passages)
        return batch_res.get("0", [])

    def retrieve_batch(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 1000,
        top_passages: int = 1000
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Retrieves top_k articles by first retrieving top_passages from FAISS,
        then aggregating to article level using MAX or mean_top2 pooling.
        """
        qids = [str(q["id"]) for q in queries]
        query_texts = [f"{(q.get('title') or '').strip()} {(q.get('text') or '').strip()}".strip() for q in queries]

        # Encode queries
        q_embs = self.model.encode(
            query_texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        ).astype(np.float32)

        k_search = min(top_passages, self.faiss_index.ntotal)
        distances, indices = self.faiss_index.search(q_embs, k=k_search)

        results: Dict[str, List[Tuple[str, float]]] = {}
        metadata = self.passage_metadata

        for q_idx, qid in enumerate(qids):
            passage_hits: List[Tuple[str, float]] = []
            passage_to_doc: Dict[str, str] = {}

            for rank_idx in range(k_search):
                p_idx = int(indices[q_idx, rank_idx])
                if p_idx < 0:
                    continue
                score = float(distances[q_idx, rank_idx])
                meta = metadata[p_idx]
                pid = meta["passage_id"]
                doc_id = meta["doc_id"]
                passage_hits.append((pid, score))
                passage_to_doc[pid] = doc_id

            # Pool passages to article level
            doc_ranked = aggregate_passages_to_articles(
                passage_hits=passage_hits,
                passage_to_doc_id=passage_to_doc,
                strategy=self.aggregation,
                top_k_docs=top_k
            )
            results[qid] = doc_ranked

        return results

