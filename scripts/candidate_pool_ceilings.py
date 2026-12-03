"""
Computes candidate pool recall ceilings for BM25 and BGE-M3 unions across various K cutoffs.
Evaluates on Train and Dev splits to determine the candidate pool size (K=500) for LambdaMART.
"""
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluator import load_qrels

def evaluate_ceilings_for_split(split_name: str, k_list=[50, 100, 150, 200, 300, 500, 1000]):
    runs_dir = PROJECT_ROOT / "runs"
    qrels_path = PROJECT_ROOT / "data" / split_name / "qrel.txt"
    qrels = load_qrels(qrels_path)

    with open(runs_dir / f"bm25_{split_name}.pkl", "rb") as f:
        bm25_run = pickle.load(f)
    with open(runs_dir / f"bge_m3_{split_name}.pkl", "rb") as f:
        bge_run = pickle.load(f)

    qids = sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x)
    total_q = len(qids)

    print(f"\n--- CANDIDATE POOL RECALL CEILINGS: {split_name.upper()} ({total_q} queries) ---")
    print(f"{'K':<6} | {'BM25 Rec@K':<12} | {'BGE-M3 Rec@K':<14} | {'Union Rec@K (Ceiling)':<22} | {'Avg Unique Docs/Q':<18}")
    print("-" * 80)

    rows = []
    for k in k_list:
        bm25_hits = 0
        bge_hits = 0
        union_hits = 0
        total_unique_cands = 0

        for qid in qids:
            gold = qrels[qid]
            b_cands = [d for d, _ in bm25_run.get(qid, [])[:k]]
            d_cands = [d for d, _ in bge_run.get(qid, [])[:k]]
            u_set = set(b_cands) | set(d_cands)

            if gold in b_cands:
                bm25_hits += 1
            if gold in d_cands:
                bge_hits += 1
            if gold in u_set:
                union_hits += 1
            total_unique_cands += len(u_set)

        b_rec = bm25_hits / total_q
        d_rec = bge_hits / total_q
        u_rec = union_hits / total_q
        avg_docs = total_unique_cands / total_q
        print(f"{k:<6} | {b_rec:<12.4f} | {d_rec:<14.4f} | {u_rec:<22.4f} | {avg_docs:<18.1f}")
        rows.append((k, b_rec, d_rec, u_rec, avg_docs))
    return rows

def main():
    print("=" * 80)
    print("STEP 5: CANDIDATE POOL SIZE & RECALL CEILINGS")
    print("=" * 80)
    k_vals = [50, 100, 150, 200, 300, 500, 1000]
    tr_rows = evaluate_ceilings_for_split("train", k_vals)
    dev_rows = evaluate_ceilings_for_split("dev", k_vals)

if __name__ == "__main__":
    main()

