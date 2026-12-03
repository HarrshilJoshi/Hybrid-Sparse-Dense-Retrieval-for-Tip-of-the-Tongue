import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from configs.config_loader import get_config
from retrievers.base import BaseRetriever

class MiniLMRetriever(BaseRetriever):
    """Dense retriever using sentence-transformers/all-MiniLM-L6-v2 over sharded embeddings."""

    def __init__(
        self,
        embeddings_dir: Optional[Union[str, Path]] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ):
        cfg = get_config()
        self.embeddings_dir = Path(embeddings_dir or cfg["paths"]["embeddings_dir"])
        self.model_name = model_name or cfg["minilm"]["model_name"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Discover embedding shards
        self.shard_files = sorted(self.embeddings_dir.glob("shard_*_emb.npy"))
        if not self.shard_files:
            raise FileNotFoundError(f"No embedding shards found in {self.embeddings_dir}")

        self.shard_docids = []
        for sf in self.shard_files:
            prefix = sf.name.replace("_emb.npy", "")
            id_f = self.embeddings_dir / f"{prefix}_docids.json"
            with open(id_f, "r", encoding="utf-8") as f:
                self.shard_docids.append(json.load(f))

        # Lazy load model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.max_seq_length = 256
        return self._model

    def retrieve(self, query: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        batch_res = self.retrieve_batch([{"id": "0", "text": query}], top_k=top_k)
        return batch_res.get("0", [])

    def retrieve_batch(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 1000
    ) -> Dict[str, List[Tuple[str, float]]]:
        qids = [str(q["id"]) for q in queries]
        query_texts = [f"{(q.get('title') or '').strip()} {(q.get('text') or '').strip()}".strip() for q in queries]

        # Encode queries
        q_embs_np = self.model.encode(
            query_texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        q_tensor = torch.tensor(q_embs_np, dtype=torch.float32)

        candidate_pool: Dict[str, List[Tuple[str, float]]] = {qid: [] for qid in qids}

        for shard_file, shard_ids in zip(self.shard_files, self.shard_docids):
            shard_embs_np = np.load(shard_file)
            shard_tensor = torch.tensor(shard_embs_np, dtype=torch.float32)

            scores_matrix = torch.matmul(q_tensor, shard_tensor.T)
            k_shard = min(top_k, shard_tensor.shape[0])
            top_scores, top_indices = torch.topk(scores_matrix, k=k_shard, dim=1)

            top_scores_np = top_scores.numpy()
            top_indices_np = top_indices.numpy()

            for q_idx, qid in enumerate(qids):
                for rank_idx in range(k_shard):
                    doc_idx = top_indices_np[q_idx, rank_idx]
                    doc_id = str(shard_ids[doc_idx])
                    score = float(top_scores_np[q_idx, rank_idx])
                    candidate_pool[qid].append((doc_id, score))

        # Consolidate top-k per query
        final_runs: Dict[str, List[Tuple[str, float]]] = {}
        for qid in qids:
            cands = candidate_pool[qid]
            cands.sort(key=lambda x: x[1], reverse=True)
            seen = set()
            deduped = []
            for d, s in cands:
                if d not in seen:
                    seen.add(d)
                    deduped.append((d, s))
                if len(deduped) >= top_k:
                    break
            final_runs[qid] = deduped

        return final_runs

