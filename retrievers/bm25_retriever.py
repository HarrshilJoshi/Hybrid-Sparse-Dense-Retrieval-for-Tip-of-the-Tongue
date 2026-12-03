import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from configs.config_loader import get_config
from retrievers.base import BaseRetriever

def sanitize_query(text: str) -> str:
    """Sanitizes natural language query text for Lucene query parser."""
    cleaned = re.sub(r'[/\\()\[\]{}:"~*?^!+&|]', ' ', text)
    return re.sub(r'\s+', ' ', cleaned).strip()

class BM25Retriever(BaseRetriever):
    """BM25 sparse retriever powered by Pyserini LuceneSearcher."""

    def __init__(
        self,
        index_dir: Optional[Union[str, Path]] = None,
        k1: Optional[float] = None,
        b: Optional[float] = None
    ):
        cfg = get_config()
        self.index_dir = Path(index_dir or cfg["paths"]["bm25_index_dir"])
        self.k1 = k1 if k1 is not None else cfg["bm25"]["k1"]
        self.b = b if b is not None else cfg["bm25"]["b"]

        # Ensure JAVA_HOME is set
        if "JAVA_HOME" not in os.environ or not Path(os.environ["JAVA_HOME"]).exists():
            default_jdk = Path("C:/Program Files/Java/jdk-22")
            if default_jdk.exists():
                os.environ["JAVA_HOME"] = str(default_jdk)
                os.environ["PATH"] = f"{str(default_jdk / 'bin')};{str(default_jdk / 'bin' / 'server')};" + os.environ.get("PATH", "")

        from pyserini.search.lucene import LuceneSearcher
        self.searcher = LuceneSearcher(str(self.index_dir))
        self.searcher.set_bm25(k1=self.k1, b=self.b)

    def retrieve(self, query: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        cleaned_query = sanitize_query(query)
        if not cleaned_query:
            return []
        hits = self.searcher.search(cleaned_query, k=top_k)
        return [(str(hit.docid), float(hit.score)) for hit in hits]

    def retrieve_batch(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 1000
    ) -> Dict[str, List[Tuple[str, float]]]:
        results = {}
        for q in queries:
            qid = str(q["id"])
            title = (q.get("title") or "").strip()
            text = (q.get("text") or "").strip()
            full_text = f"{title} {text}".strip()
            results[qid] = self.retrieve(full_text, top_k=top_k)
        return results

