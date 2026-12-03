import os
import sys
from pathlib import Path

# Ensure JAVA_HOME is set for PyJNIus / Pyserini
if "JAVA_HOME" not in os.environ or not Path(os.environ["JAVA_HOME"]).exists():
    default_jdk = Path("C:/Program Files/Java/jdk-22")
    if default_jdk.exists():
        os.environ["JAVA_HOME"] = str(default_jdk)
        os.environ["PATH"] = f"{str(default_jdk / 'bin')};{str(default_jdk / 'bin' / 'server')};" + os.environ.get("PATH", "")

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
BM25_INDEX_DIR = INDEX_DIR / "lucene-index-tot"
PYSERINI_DOCS_DIR = DATA_DIR / "pyserini_docs"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
RUNS_DIR = BASE_DIR / "runs"
RESULTS_DIR = BASE_DIR / "results"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
TESTS_DIR = BASE_DIR / "tests"

# Ensure directories exist
for p in [DATA_DIR, INDEX_DIR, EMBEDDINGS_DIR, RUNS_DIR, RESULTS_DIR, NOTEBOOKS_DIR, TESTS_DIR, PYSERINI_DOCS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Data Files
CORPUS_JSONL_ZIP = DATA_DIR / "corpus.jsonl.zip"
CORPUS_JSONL = DATA_DIR / "corpus.jsonl"

TRAIN_ZIP = DATA_DIR / "train.zip"
TRAIN_JSONL = DATA_DIR / "train" / "queries.jsonl"
TRAIN_QRELS = DATA_DIR / "train" / "qrel.txt"

DEV_ZIP = DATA_DIR / "dev.zip"
DEV_JSONL = DATA_DIR / "dev" / "queries.jsonl"
DEV_QRELS = DATA_DIR / "dev" / "qrel.txt"

TEST_ZIP = DATA_DIR / "test.zip"
TEST_JSONL = DATA_DIR / "test" / "queries.jsonl"
TEST_QRELS = DATA_DIR / "test_qrels.txt"

WIKIPAGE_TO_IMDB = DATA_DIR / "wikipage_id_to_imdb.json"

OFFICIAL_RUNS_DIR = DATA_DIR / "official_runs"
OFFICIAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility Seed
RANDOM_SEED = 42

# BM25 Parameters
BM25_K1 = 0.8
BM25_B = 1.0

# Dense Retrieval Settings
DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_MAX_SEQ_LENGTH = 256
DENSE_DOC_MAX_CHARS = 1000  # page_title + ". " + first 1000 characters of text
DENSE_BATCH_SIZE = 128
DENSE_EMBEDDING_DIM = 384

# Fusion & RRF Settings
RRF_K_GRID = [10, 30, 60, 100]
ALPHA_GRID = [round(x * 0.1, 1) for x in range(11)]  # [0.0, 0.1, ..., 1.0]
TOP_K_RETRIEVAL = 1000
