from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

class BaseRetriever(ABC):
    """Abstract base class for all retrievers (sparse, dense, late-interaction)."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        """
        Retrieves top_k documents for a single query text.
        Returns: List of (doc_id, score) sorted descending by score.
        """
        pass

    @abstractmethod
    def retrieve_batch(
        self,
        queries: List[Dict[str, Any]],
        top_k: int = 1000
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Retrieves top_k documents for a batch of query objects (dicts with 'id', 'title', 'text').
        Returns: Dict mapping qid -> List of (doc_id, score).
        """
        pass

