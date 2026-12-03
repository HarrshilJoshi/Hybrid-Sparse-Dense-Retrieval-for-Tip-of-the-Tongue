from collections import defaultdict
from typing import Dict, List, Literal, Tuple
import numpy as np

def aggregate_passages_to_articles(
    passage_hits: List[Tuple[str, float]],
    passage_to_doc_id: Dict[str, str],
    strategy: Literal["max", "mean_top2"] = "max",
    top_k_docs: int = 1000
) -> List[Tuple[str, float]]:
    """
    Aggregates ranked passage scores to article-level scores.
    
    Args:
        passage_hits: List of (passage_id, score) sorted descending by score.
        passage_to_doc_id: Mapping from passage_id -> doc_id.
        strategy: Aggregation method ("max" or "mean_top2").
        top_k_docs: Maximum number of articles to return.
        
    Returns:
        List of (doc_id, aggregated_score) sorted descending by score.
    """
    doc_scores = defaultdict(list)
    for pid, score in passage_hits:
        doc_id = passage_to_doc_id.get(pid, pid.split("_p")[0] if "_p" in pid else pid)
        doc_scores[str(doc_id)].append(float(score))
        
    aggregated = []
    for doc_id, scores in doc_scores.items():
        if strategy == "max":
            agg_score = max(scores)
        elif strategy == "mean_top2":
            if len(scores) == 1:
                agg_score = scores[0]
            else:
                top2 = sorted(scores, reverse=True)[:2]
                agg_score = float(np.mean(top2))
        else:
            raise ValueError(f"Unknown pooling strategy: {strategy}. Must be 'max' or 'mean_top2'.")
            
        aggregated.append((doc_id, agg_score))
        
    # Sort descending by aggregated score
    aggregated.sort(key=lambda x: x[1], reverse=True)
    return aggregated[:top_k_docs]

