import json
import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

def format_size(num_bytes: int) -> str:
    for unit in ['B', 'KB', 'MB', 'GB']:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"

def inspect_dataset():
    print("=" * 80)
    print("PHASE 0: DATASET INSPECTION & VALIDATION REPORT")
    print("=" * 80)
    
    # 1. File List and Sizes in data/
    print("\n--- 1. Data Directory File List & Sizes ---")
    data_files = sorted(config.DATA_DIR.rglob("*"))
    for f in data_files:
        if f.is_file():
            rel_path = f.relative_to(config.DATA_DIR)
            size = format_size(f.stat().st_size)
            print(f"  {str(rel_path):<35} : {size}")

    # 2. Inspect Qrels
    print("\n--- 2. Qrels Format & Counts ---")
    qrels = {}  # split -> dict: query_id -> gold_doc_id
    for split, qrel_path in [("train", config.TRAIN_QRELS), ("dev", config.DEV_QRELS), ("test", config.TEST_QRELS)]:
        if not qrel_path.exists():
            # Check if train/dev unpacked as qrel.txt inside subfolder or data/
            alt_path = config.DATA_DIR / f"{split}" / "qrel.txt"
            if not alt_path.exists():
                alt_path = config.DATA_DIR / "qrel.txt"
            if alt_path.exists():
                qrel_path = alt_path

        if qrel_path.exists():
            split_qrels = {}
            with open(qrel_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        # TREC format: qid 0 docid rel
                        qid, _, docid, rel = parts[0], parts[1], parts[2], parts[3]
                        if int(rel) > 0:
                            split_qrels[qid] = docid
            qrels[split] = split_qrels
            print(f"  {split.upper()} Qrels: {len(split_qrels)} entries (Source: {qrel_path.name})")
            # Show first 2 lines as sample
            with open(qrel_path, "r", encoding="utf-8") as f:
                samples = [f.readline().strip() for _ in range(2)]
            print(f"    Sample lines: {samples}")
        else:
            print(f"  {split.upper()} Qrels NOT FOUND at {qrel_path}")

    # 3. Inspect Queries (Train, Dev, Test)
    print("\n--- 3. Query Counts, Schema & Alignment with Qrels ---")
    query_samples = {}
    query_splits = [("train", config.TRAIN_JSONL), ("dev", config.DEV_JSONL), ("test", config.TEST_JSONL)]
    
    all_gold_doc_ids = set()
    for s, q_dict in qrels.items():
        all_gold_doc_ids.update(q_dict.values())

    for split, q_path in query_splits:
        if not q_path.exists():
            alt_path = config.DATA_DIR / f"{split}" / f"{split}.jsonl"
            if alt_path.exists():
                q_path = alt_path
            else:
                alt_path = config.DATA_DIR / f"{split}.json"
                if alt_path.exists():
                    q_path = alt_path

        if q_path.exists():
            count = 0
            keys_seen = set()
            mismatches = 0
            gold_in_jsonl_count = 0
            samples = []
            
            with open(q_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    count += 1
                    keys_seen.update(item.keys())
                    qid = str(item.get("id"))
                    wiki_id = str(item.get("wikipedia_id")) if item.get("wikipedia_id") is not None else None
                    if wiki_id:
                        gold_in_jsonl_count += 1
                    
                    if split in qrels and qid in qrels[split]:
                        gold_id = str(qrels[split][qid])
                        if wiki_id and wiki_id != gold_id:
                            mismatches += 1
                    
                    if len(samples) < 3:
                        samples.append(item)
            
            query_samples[split] = samples
            print(f"  {split.upper()} Queries: {count} queries found in {q_path.name}")
            print(f"    Fields: {sorted(list(keys_seen))}")
            print(f"    Queries with 'wikipedia_id' field: {gold_in_jsonl_count}/{count}")
            if split in qrels:
                print(f"    Qrels vs 'wikipedia_id' agreement: {count - mismatches}/{count} match perfectly (mismatches: {mismatches})")
        else:
            print(f"  {split.upper()} Query file NOT FOUND at {q_path}")

    # 4. Stream Corpus: Count docs, verify schema, check gold ID presence
    print("\n--- 4. Corpus Streaming Inspection ---")
    corpus_path = config.CORPUS_JSONL
    if not corpus_path.exists():
        # Check if inside a subfolder
        alt = list(config.DATA_DIR.glob("**/corpus.jsonl"))
        if alt:
            corpus_path = alt[0]

    corpus_doc_count = 0
    corpus_keys = set()
    sample_docs = []
    gold_ids_found = set()

    if corpus_path.exists():
        print(f"  Streaming corpus from {corpus_path}...")
        with open(corpus_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                corpus_doc_count += 1
                doc = json.loads(line)
                doc_id = str(doc.get("doc_id"))
                
                if doc_id in all_gold_doc_ids:
                    gold_ids_found.add(doc_id)
                
                if corpus_doc_count <= 3:
                    corpus_keys.update(doc.keys())
                    sample_docs.append({
                        "doc_id": doc.get("doc_id"),
                        "page_title": doc.get("page_title"),
                        "text_snippet": (doc.get("text") or "")[:200].replace("\n", " "),
                        "abstract_snippet": ((doc.get("sections") or {}).get("abstract") or "")[:150].replace("\n", " "),
                    })
                
                if corpus_doc_count % 50000 == 0:
                    print(f"    Streamed {corpus_doc_count:,} documents...")
        
        print(f"  Total Corpus Documents: {corpus_doc_count:,} (Expected: 231,618)")
        print(f"  Corpus Fields Verified: {sorted(list(corpus_keys))}")
        print(f"  Gold Documents Verification:")
        print(f"    Total unique gold IDs across all splits: {len(all_gold_doc_ids)}")
        print(f"    Gold IDs found in corpus: {len(gold_ids_found)} / {len(all_gold_doc_ids)}")
        missing_gold = all_gold_doc_ids - gold_ids_found
        if missing_gold:
            print(f"    WARNING: Missing Gold IDs ({len(missing_gold)}): {list(missing_gold)[:5]}")
        else:
            print(f"    SUCCESS: 100% of gold IDs exist in the corpus!")
    else:
        print(f"  Corpus file NOT FOUND at {corpus_path}")

    # 5. Print Sample Queries (first 3 from train or dev)
    print("\n--- 5. Sample Queries (First 3 from Train Split) ---")
    if "train" in query_samples:
        for i, q in enumerate(query_samples["train"], 1):
            print(f"  [Sample Query {i}]")
            print(f"    ID: {q.get('id')}")
            print(f"    Title: {q.get('title')}")
            text = q.get('text', '').replace('\n', ' ')
            print(f"    Text: {text[:250]}..." if len(text) > 250 else f"    Text: {text}")
            print(f"    Gold Doc ID (wikipedia_id): {q.get('wikipedia_id')}")
            ann = q.get('sentence_annotations', [])
            print(f"    Sentence Annotations Count: {len(ann)}")
            if ann:
                print(f"    Sample Annotation 1: text='{ann[0].get('text')}', labels={ann[0].get('labels')}")

    # 6. Print Sample Documents
    print("\n--- 6. Sample Corpus Documents (First 3 Documents) ---")
    for i, d in enumerate(sample_docs, 1):
        print(f"  [Sample Doc {i}]")
        print(f"    Doc ID: {d['doc_id']}")
        print(f"    Title: {d['page_title']}")
        print(f"    Text (first 200 chars): {d['text_snippet']}")
        print(f"    Abstract (first 150 chars): {d['abstract_snippet']}")

    print("\n" + "=" * 80)
    print("PHASE 0 INSPECTION COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    inspect_dataset()
