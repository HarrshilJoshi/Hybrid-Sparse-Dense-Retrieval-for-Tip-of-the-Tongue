"""
Step 2: 5-Dev-Query Sanity Check.
For the first 5 queries in dev/queries.jsonl:
- Retrieve with BGE-M3 (MAX pooling) against the full 839,893-passage FAISS index.
- Print top 5 retrieved article titles and the gold article's rank.
"""
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config_loader import get_config
from eval.evaluator import load_qrels
from retrievers.bge_m3_retriever import BGEM3PassageRetriever

def main():
    cfg = get_config()
    dev_queries_path = PROJECT_ROOT / "data" / "dev" / "queries.jsonl"
    dev_qrels_path = PROJECT_ROOT / "data" / "dev" / "qrel.txt"
    corpus_path = PROJECT_ROOT / "data" / "corpus.jsonl"

    qrels = load_qrels(dev_qrels_path)

    # Load first 5 dev queries
    dev_queries = []
    with open(dev_queries_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                dev_queries.append(json.loads(line))
            if len(dev_queries) == 5:
                break

    # Load article titles for gold articles
    needed_golds = {qrels[str(q["id"])] for q in dev_queries if str(q["id"]) in qrels}
    gold_titles = {}
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            did = str(item["doc_id"])
            if did in needed_golds:
                gold_titles[did] = item.get("page_title", "")
                if len(gold_titles) == len(needed_golds):
                    break

    print("=" * 80)
    print("STEP 2: BGE-M3 5-DEV-QUERY SANITY CHECK (FULL CORPUS)")
    print("=" * 80)

    retriever = BGEM3PassageRetriever()
    metadata = retriever.passage_metadata

    # Create mapping of doc_id -> title from passage metadata
    doc_id_to_title = {}
    for p in metadata:
        did = str(p["doc_id"])
        if did not in doc_id_to_title:
            doc_id_to_title[did] = p.get("title", "")

    t0 = time.time()
    results = retriever.retrieve_batch(dev_queries, top_k=1000, top_passages=1000)
    print(f"\nRetrieval for 5 queries completed in {time.time()-t0:.2f}s.\n")

    for idx, q in enumerate(dev_queries, 1):
        qid = str(q["id"])
        query_text = f"{(q.get('title') or '').strip()} {(q.get('text') or '').strip()}".strip()
        gold_id = qrels.get(qid, "UNKNOWN")
        gold_title = gold_titles.get(gold_id, doc_id_to_title.get(gold_id, "Unknown Title"))

        ranked_docs = results.get(qid, [])
        ranked_doc_ids = [d for d, _ in ranked_docs]

        gold_rank = (ranked_doc_ids.index(gold_id) + 1) if gold_id in ranked_doc_ids else ">1000 (unretrieved)"

        print(f"--- [Query {idx}] QID: {qid} ---")
        print(f"Query: \"{query_text[:120]}...\"")
        print(f"Gold Document: [{gold_id}] \"{gold_title}\"")
        print(f"Gold Rank: {gold_rank}")
        print("Top 5 Retrieved Articles:")
        for r_idx, (did, score) in enumerate(ranked_docs[:5], 1):
            title = doc_id_to_title.get(did, "Unknown Title")
            is_gold = " <-- [GOLD MATCH!]" if did == gold_id else ""
            print(f"  {r_idx}. [{did}] \"{title}\" (score: {score:.4f}){is_gold}")
        print()

if __name__ == "__main__":
    main()

