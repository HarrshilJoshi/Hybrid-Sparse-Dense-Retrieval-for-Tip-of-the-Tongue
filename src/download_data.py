import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

DOWNLOAD_TARGETS = [
    {
        "name": "corpus.jsonl.zip",
        "url": "https://surfdrive.surf.nl/files/index.php/s/sWLysSXtFRLz8R1/download",
        "dest": config.CORPUS_JSONL_ZIP,
        "md5": "3bdf2941d256c88d1fbfd9dbc483f43d",
        "extract": True,
        "extract_dest": config.DATA_DIR,
    },
    {
        "name": "train.zip",
        "url": "https://surfdrive.surf.nl/files/index.php/s/KJFwx32qMT7Tinh/download",
        "dest": config.TRAIN_ZIP,
        "md5": "f5e7e07e409f214b5a67af7e23b231c7",
        "extract": True,
        "extract_dest": config.DATA_DIR,
    },
    {
        "name": "dev.zip",
        "url": "https://surfdrive.surf.nl/files/index.php/s/F1mUvAW06gn7OdP/download",
        "dest": config.DEV_ZIP,
        "md5": "40ef6eace079a40f23237005db1b0f1a",
        "extract": True,
        "extract_dest": config.DATA_DIR,
    },
    {
        "name": "test.zip",
        "url": "https://surfdrive.surf.nl/files/index.php/s/qQCQ1iRZvj712kv/download",
        "dest": config.TEST_ZIP,
        "md5": "756b77a2725f0960defb3a9b12d95334",
        "extract": True,
        "extract_dest": config.DATA_DIR,
    },
    {
        "name": "test_qrels.txt",
        "url": "https://trec.nist.gov/data/tot/2023-qrels.txt",
        "dest": config.TEST_QRELS,
        "md5": None,  # official note: no MD5 given
        "extract": False,
    },
    {
        "name": "wikipage_id_to_imdb.json.zip",
        "url": "https://surfdrive.surf.nl/files/index.php/s/6C1ih8E2SMcQyXR/download",
        "dest": config.DATA_DIR / "wikipage_id_to_imdb.json.zip",
        "md5": "c837316e9374b577974dc14b12a15a2c",
        "extract": True,
        "extract_dest": config.DATA_DIR,
    },
]

OFFICIAL_RUNS = [
    ("bm25_train.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/bm25/train.run"),
    ("bm25_dev.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/bm25/dev.run"),
    ("bm25_test.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/bm25/test.run"),
    ("distilbert_train.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/distilbert/train.run"),
    ("distilbert_dev.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/distilbert/dev.run"),
    ("distilbert_test.run", "https://raw.githubusercontent.com/TREC-ToT/bench/main/trec24/runs_2023/distilbert/test.run"),
]

def calculate_md5(filepath: Path) -> str:
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024 * 8):  # 8MB chunks
            hasher.update(chunk)
    return hasher.hexdigest()

def download_file(url: str, dest: Path, max_retries: int = 10) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp_dest = dest.with_suffix(dest.suffix + ".tmp")
    
    for attempt in range(1, max_retries + 1):
        print(f"Downloading {url} -> {dest.name} (Attempt {attempt}/{max_retries})...")
        cmd = ["curl.exe", "-L", "-f", "-k", "-C", "-", "--retry", "5", "--retry-delay", "2", "--progress-bar", "-o", str(temp_dest), url]
        try:
            res = subprocess.run(cmd, check=True)
            if temp_dest.exists() and temp_dest.stat().st_size > 0:
                if dest.exists():
                    dest.unlink(missing_ok=True)
                temp_dest.rename(dest)
                print(f"  Successfully downloaded {dest.name} ({dest.stat().st_size} bytes)")
                return True
        except Exception as e:
            print(f"Curl interrupted or failed (attempt {attempt}): {e}")
            import time
            time.sleep(2)
    return False

def verify_and_extract():
    print("=" * 60)
    print("STEP 1: Downloading & Verifying TREC 2023 ToT Data")
    print("=" * 60)

    for item in DOWNLOAD_TARGETS:
        dest = Path(item["dest"])
        name = item["name"]
        expected_md5 = item["md5"]
        
        need_download = True
        if dest.exists():
            if expected_md5:
                print(f"Checking existing file {name}...")
                actual_md5 = calculate_md5(dest)
                if actual_md5.lower() == expected_md5.lower():
                    print(f"  {name} MD5 verified: {actual_md5}")
                    need_download = False
                else:
                    print(f"  {name} MD5 mismatch (expected {expected_md5}, got {actual_md5}). Re-downloading...")
            else:
                print(f"  {name} already exists (no MD5 check needed).")
                need_download = False
        
        if need_download:
            success = download_file(item["url"], dest)
            if not success:
                print(f"CRITICAL: Failed to download {name} from {item['url']}")
                sys.exit(1)
            
            if expected_md5:
                actual_md5 = calculate_md5(dest)
                if actual_md5.lower() != expected_md5.lower():
                    print(f"CRITICAL: MD5 verification failed for {name}!")
                    print(f"  Expected: {expected_md5}")
                    print(f"  Actual:   {actual_md5}")
                    sys.exit(1)
                else:
                    print(f"  {name} MD5 verified successfully: {actual_md5}")

        if item.get("extract", False):
            extract_dest = Path(item["extract_dest"])
            print(f"Extracting {name} to {extract_dest}...")
            with zipfile.ZipFile(dest, "r") as zip_ref:
                zip_ref.extractall(extract_dest)
            print(f"  Extracted {name} successfully.")

    print("\n" + "=" * 60)
    print("STEP 2: Downloading Official Baseline Runs")
    print("=" * 60)
    for filename, url in OFFICIAL_RUNS:
        out_path = config.OFFICIAL_RUNS_DIR / filename
        if not out_path.exists():
            success = download_file(url, out_path)
            if not success and "distilbert" in filename:
                alt_url = url.replace("raw.githubusercontent.com/TREC-ToT/bench/main", "github.com/TREC-ToT/bench/raw/main")
                print(f"Retrying DistilBERT run from fallback URL: {alt_url}")
                download_file(alt_url, out_path)
        else:
            print(f"  {filename} already downloaded.")

if __name__ == "__main__":
    verify_and_extract()
