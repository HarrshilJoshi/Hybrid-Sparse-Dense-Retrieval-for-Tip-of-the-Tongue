from typing import Dict, List, Set, Tuple

def round_robin_merge(
    bm25_run: Dict[str, List[Tuple[str, float]]],
    dense_run: Dict[str, List[Tuple[str, float]]],
    max_k: int = 1000
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Round-Robin interleaving of BM25 and Dense lists with deduplication.
    Rank 1 from BM25, Rank 1 from Dense, Rank 2 from BM25, etc.
    """
    all_qids = sorted(set(bm25_run.keys()) | set(dense_run.keys()), key=lambda x: int(x) if x.isdigit() else x)
    merged_run = {}

    for qid in all_qids:
        b_docs = [d for d, _ in bm25_run.get(qid, [])]
        d_docs = [d for d, _ in dense_run.get(qid, [])]

        seen: Set[str] = set()
        merged_docs: List[Tuple[str, float]] = []
        max_len = max(len(b_docs), len(d_docs))

        for i in range(max_len):
            if i < len(b_docs):
                d = b_docs[i]
                if d not in seen:
                    seen.add(d)
                    rank = len(merged_docs) + 1
                    merged_docs.append((d, 1.0 / rank))
                    if len(merged_docs) >= max_k:
                        break
            if i < len(d_docs):
                d = d_docs[i]
                if d not in seen:
                    seen.add(d)
                    rank = len(merged_docs) + 1
                    merged_docs.append((d, 1.0 / rank))
                    if len(merged_docs) >= max_k:
                        break

        merged_run[qid] = merged_docs

    return merged_run

