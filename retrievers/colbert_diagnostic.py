import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

def run_colbert_recall_diagnostic(
    qrels: Dict[str, str],
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    colbert_run: Optional[Dict[str, List[Tuple[str, float]]]] = None,
    top_k: int = 100
) -> Dict[str, Any]:
    """
    Diagnostic analysis:
    Computes how many relevant documents ColBERT retrieves in its top-100 that
    neither BM25 nor BGE-M3 retrieved in their top-100.
    """
    qids = sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x)
    
    bm25_found = 0
    dense_found = 0
    either_found = 0
    colbert_found = 0
    colbert_unique_recoveries = []

    for qid in qids:
        gold = str(qrels[qid])
        b_top = [str(d) for d, _ in bm25_run.get(qid, [])[:top_k]]
        d_top = [str(d) for d, _ in dense_run.get(qid, [])[:top_k]]
        c_top = [str(d) for d, _ in (colbert_run.get(qid, []) if colbert_run else [])[:top_k]]

        in_b = gold in b_top
        in_d = gold in d_top
        in_c = gold in c_top if colbert_run else False

        if in_b:
            bm25_found += 1
        if in_d:
            dense_found += 1
        if in_b or in_d:
            either_found += 1
        if in_c:
            colbert_found += 1

        # Check if ColBERT uniquely found gold document when both BM25 and dense missed it
        if in_c and not (in_b or in_d):
            colbert_unique_recoveries.append({
                "qid": qid,
                "gold_doc_id": gold,
                "colbert_rank": c_top.index(gold) + 1
            })

    total_q = len(qids)
    diagnostic_result = {
        "top_k": top_k,
        "total_queries": total_q,
        "bm25_recall_at_k": bm25_found / total_q,
        "dense_recall_at_k": dense_found / total_q,
        "bm25_or_dense_recall_at_k": either_found / total_q,
        "colbert_recall_at_k": (colbert_found / total_q) if colbert_run else None,
        "colbert_unique_relevant_count": len(colbert_unique_recoveries),
        "colbert_unique_recoveries": colbert_unique_recoveries,
        "recommendation": (
            "Integrate ColBERT as candidate source and LTR feature."
            if len(colbert_unique_recoveries) >= 3
            else "ColBERT incremental unique gain is negligible (< 3 unique queries); recommend relying on BM25 + BGE-M3 to avoid excessive latency."
        )
    }

    return diagnostic_result

