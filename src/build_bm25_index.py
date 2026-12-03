"""
Builds the Lucene inverted index using Pyserini for Phase 2 BM25 Baseline (E1).
Streams data/corpus.jsonl line-by-line into formatted JSONL: {"id": doc_id, "contents": page_title + "\\n" + text}.
Then indexes the collection with Pyserini Lucene indexer.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

def prepare_pyserini_docs():
    output_file = config.PYSERINI_DOCS_DIR / "docs.jsonl"
    
    # Check if already generated
    if output_file.exists():
        line_count = 0
        with open(output_file, "r", encoding="utf-8") as f:
            for _ in f:
                line_count += 1
        if line_count == 231852:
            print(f"[PREP] Formatted docs already exist: {output_file} ({line_count:,} docs). Skipping prep.")
            return output_file
        else:
            print(f"[PREP] Existing formatted docs has {line_count:,} lines != 231,852. Re-generating...")
            output_file.unlink()

    print(f"[PREP] Streaming {config.CORPUS_JSONL} to {output_file}...")
    count = 0
    with open(config.CORPUS_JSONL, "r", encoding="utf-8") as in_f, \
         open(output_file, "w", encoding="utf-8") as out_f:
        for line in in_f:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item["doc_id"])
            title = (item.get("page_title") or "").strip()
            text = (item.get("text") or "").strip()
            contents = f"{title}\n{text}"
            
            pyserini_doc = {
                "id": doc_id,
                "contents": contents
            }
            out_f.write(json.dumps(pyserini_doc) + "\n")
            count += 1
            if count % 50000 == 0:
                print(f"  Streamed and formatted {count:,} docs...")

    print(f"[PREP] Finished formatting {count:,} documents into {output_file}")
    return output_file

def build_index():
    print("=" * 80)
    print("PHASE 2: BUILDING LUCENE INVERTED INDEX VIA PYSERINI")
    print("=" * 80)

    # Step 1: Prepare documents
    prepare_pyserini_docs()

    # Step 2: Build index via Pyserini
    print(f"\n[INDEX] Building Lucene index at: {config.BM25_INDEX_DIR}")
    
    # Ensure JAVA_HOME is passed
    env = os.environ.copy()
    if "JAVA_HOME" not in env or not Path(env["JAVA_HOME"]).exists():
        env["JAVA_HOME"] = "C:\\Program Files\\Java\\jdk-22"
    env["PATH"] = f"{env['JAVA_HOME']}\\bin;{env['JAVA_HOME']}\\bin\\server;" + env.get("PATH", "")

    cmd = [
        sys.executable,
        "-m", "pyserini.index.lucene",
        "-collection", "JsonCollection",
        "-input", str(config.PYSERINI_DOCS_DIR),
        "-index", str(config.BM25_INDEX_DIR),
        "-generator", "DefaultLuceneDocumentGenerator",
        "-threads", "8",
        "-storePositions",
        "-storeDocvectors"
    ]
    
    print(f"  Executing command: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, text=True, capture_output=True)
    print(result.stdout)
    if result.stderr:
        print("STDERR:")
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(f"Indexing failed with return code {result.returncode}")

    # Step 3: Verify index
    print("\n[VERIFY] Verifying Lucene index with LuceneSearcher...")
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(str(config.BM25_INDEX_DIR))
    num_docs = searcher.num_docs
    print(f"  Successfully loaded index! Total indexed documents: {num_docs:,}")
    assert num_docs == 231852, f"Expected 231,852 documents, but got {num_docs:,}"
    print("  Index validation PASSED!")

if __name__ == "__main__":
    build_index()
