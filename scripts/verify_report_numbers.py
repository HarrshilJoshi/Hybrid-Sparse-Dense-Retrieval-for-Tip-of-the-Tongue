import json
import csv
import re
from pathlib import Path

def verify():
    print("=== CROSS-CHECKING REPORT NUMBERS AGAINST SAVED ARTIFACTS ===")
    
    with open("report/main.tex", "r", encoding="utf-8") as f:
        tex = f.read()

    # Load test results
    with open("results/final_test_results.json", "r", encoding="utf-8") as f:
        final_test = json.load(f)
        
    table = {row["system"]: row for row in final_test["results_table"]}
    
    checks = [
        ("E1: BM25 (Pyserini)", "0.1371"),
        ("E2: MiniLM (Doc-level)", "0.0773"),
        ("E3: BGE-M3 (Passage MAX)", "0.1396"),
        ("E4: BM25 + BGE-M3 Fixed RRF", "0.1956"),
        ("Adaptive: Random Forest RRF", "0.1869"),
        ("LTR-Standard (LambdaMART)", "0.1783"),
        ("LTR-ToT (+ Uncertainty)", "0.1780"),
    ]
    
    mismatches = 0
    for name, exp in checks:
        val = table[name]["ndcg@1000"]
        val_str = f"{val:.4f}"
        if val_str != exp:
            print(f"FAILED: {name} in JSON is {val_str}, expected {exp}")
            mismatches += 1
        elif exp not in tex:
            print(f"FAILED: {exp} for {name} not found in main.tex")
            mismatches += 1
        else:
            print(f"MATCH: {name} -> {exp} verified in JSON and main.tex")
            
    # Check p-values in significance table
    sig_checks = [
        ("P2-E4 vs BM25 p-value", "0.0005"),
        ("P2-E4 vs MiniLM p-value", "0.0000"),
        ("P2-E4 vs BGE-M3 p-value", "0.0005"),
        ("P2-E3 vs MiniLM p-value", "0.0001"),
        ("P2-E4 vs Linear p-value", "0.1694"),
        ("P2-E4 vs Adaptive RF p-value", "0.2335"),
        ("P2-E4 vs LTR-Std p-value", "0.1771"),
        ("P2-E4 vs LTR-ToT p-value", "0.1511"),
        ("LTR-ToT vs LTR-Std p-value", "0.9387"),
    ]
    for label, exp_p in sig_checks:
        if exp_p in tex:
            print(f"MATCH: {label} -> {exp_p} found in main.tex")
        else:
            print(f"FAILED: {label} -> {exp_p} NOT found in main.tex")
            mismatches += 1

    # Check candidate pool ceilings
    ceiling_checks = [
        ("K=500 Train Union Ceiling", "0.5067"),
        ("K=500 Dev Union Ceiling", "0.5400"),
        ("K=1000 Train Union Ceiling", "0.6133"),
        ("K=1000 Dev Union Ceiling", "0.6200"),
        ("Train Capture Ratio", "82.62\\%"),
        ("Dev Capture Ratio", "87.10\\%"),
    ]
    for label, exp_c in ceiling_checks:
        clean_exp = exp_c.replace("\\", "")
        if exp_c in tex or clean_exp in tex:
            print(f"MATCH: {label} -> {clean_exp} verified in main.tex")
        else:
            print(f"FAILED: {label} -> {exp_c} NOT found in main.tex")
            mismatches += 1

    print(f"\n==========================================")
    print(f"VERIFICATION FINISHED. Total Mismatches: {mismatches}")
    print(f"==========================================")

if __name__ == "__main__":
    verify()
