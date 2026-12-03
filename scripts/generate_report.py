"""
Stage F: Comprehensive Evaluation Report Generator.
Computes:
  - Metrics: NDCG@1000, MRR@1000, Recall@10, Recall@100, Recall@1000
  - Statistical significance: paired bootstrap (10,000 resamples) and paired t-tests
    comparing E8 and E9 against E4 and E7
  - Failure analysis: Top 10 queries helped most and top 10 queries hurt most with diagnostic explanations
  - Outputs: results/final_results_table.md, results/final_results_table.csv, results/failure_analysis.md
"""
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from configs.config_loader import get_config
from eval.evaluator import (
    evaluate_run,
    load_qrels,
    paired_bootstrap_test,
    paired_t_test,
    read_trec_run
)

def analyze_query_characteristics(query_text: str) -> str:
    """Provides a brief linguistic explanation of query properties."""
    from src.features import count_hedges, has_negation
    hedges = count_hedges(query_text)
    neg = has_negation(query_text)
    words = len(query_text.split())

    notes = []
    if hedges >= 3:
        notes.append(f"Heavy hedging ({hedges} markers)")
    elif hedges >= 1:
        notes.append(f"Mild hedging ({hedges} markers)")
    else:
        notes.append("No hedging (confident)")

    if neg:
        notes.append("contains negation")
    if words > 100:
        notes.append("verbose description")
    elif words < 30:
        notes.append("terse description")

    return "; ".join(notes)

def generate_report(split: str = "dev"):
    cfg = get_config()
    runs_dir = Path(cfg["paths"]["runs_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    qrel_path = Path(cfg["paths"][f"{split}_qrels"])
    qrels = load_qrels(qrel_path)
    queries_path = Path(cfg["paths"][f"{split}_queries"])

    queries_dict = {}
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                queries_dict[str(item["id"])] = item

    exp_files = {
        "E1 BM25": runs_dir / f"bm25_{split}.run",
        "E2 MiniLM": runs_dir / f"dense_{split}.run",
        "E3 BGE-M3 Passage": runs_dir / f"bge_m3_{split}.run",
        "E4 BM25+BGE-M3 Fixed": runs_dir / f"fusion_e4_{split}.run",
        "E5 Adaptive Tree (Old)": runs_dir / f"adaptive_e8_{split}.run",
        "E7 LambdaMART Standard": runs_dir / f"ltr_standard_{split}.run",
        "E8 LambdaMART ToT": runs_dir / f"ltr_tot_{split}.run",
        "E9 Full System": runs_dir / f"full_system_{split}.run"
    }

    results = {}
    per_query_ndcgs = {}
    per_query_ranks = {}

    for name, path in exp_files.items():
        if path.exists():
            run_dict = read_trec_run(path)
            means, per_q, qids = evaluate_run(run_dict, qrels)
            results[name] = means
            per_query_ndcgs[name] = {qid: per_q["ndcg@1000"][i] for i, qid in enumerate(qids)}
            per_query_ranks[name] = {qid: per_q["gold_rank"][i] for i, qid in enumerate(qids)}
        else:
            print(f"Notice: run file {path.name} not found yet.")

    if not results:
        print("No run files available yet to generate report.")
        return

    # Statistical significance comparisons
    comparisons = []
    baseline_pairs = [
        ("E8 LambdaMART ToT", "E4 BM25+BGE-M3 Fixed"),
        ("E8 LambdaMART ToT", "E7 LambdaMART Standard"),
        ("E9 Full System", "E4 BM25+BGE-M3 Fixed"),
        ("E9 Full System", "E7 LambdaMART Standard"),
    ]

    for sys_a, sys_b in baseline_pairs:
        if sys_a in per_query_ndcgs and sys_b in per_query_ndcgs:
            qids = sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x)
            scores_a = np.array([per_query_ndcgs[sys_a][q] for q in qids])
            scores_b = np.array([per_query_ndcgs[sys_b][q] for q in qids])
            boot = paired_bootstrap_test(scores_a, scores_b, seed=cfg["seed"])
            ttest = paired_t_test(scores_a, scores_b)
            comparisons.append({
                "comparison": f"{sys_a} vs {sys_b}",
                "mean_diff": boot["mean_diff"],
                "ci_lower": boot["ci_lower"],
                "ci_upper": boot["ci_upper"],
                "bootstrap_p": boot["p_value"],
                "ttest_p": ttest["p_value"]
            })

    # Generate Markdown Table
    md_lines = [
        f"# Experimental Results Table ({split.upper()} Split)",
        "",
        "| Experiment ID | System Description | NDCG@1000 | MRR@1000 | Recall@1000 | Recall@100 | Recall@10 | Success@10 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for name, m in results.items():
        md_lines.append(
            f"| **{name.split()[0]}** | {name} | **{m['ndcg@1000']:.4f}** | {m['mrr@1000']:.4f} | {m['recall@1000']:.4f} | {m['recall@100']:.4f} | {m.get('recall@10', 0.0):.4f} | {m['success@10']:.4f} |"
        )

    md_lines.append("\n## Statistical Significance Tests")
    md_lines.append("| Comparison | Mean Diff | 95% Bootstrap CI | Bootstrap p-val | Paired t-test p-val |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for comp in comparisons:
        sig = "***" if comp["bootstrap_p"] < 0.001 else "**" if comp["bootstrap_p"] < 0.01 else "*" if comp["bootstrap_p"] < 0.05 else "ns"
        md_lines.append(
            f"| {comp['comparison']} | {comp['mean_diff']:+.4f} | [{comp['ci_lower']:+.4f}, {comp['ci_upper']:+.4f}] | {comp['bootstrap_p']:.4f} ({sig}) | {comp['ttest_p']:.4f} |"
        )

    md_content = "\n".join(md_lines)
    with open(results_dir / f"final_results_{split}.md", "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Saved results markdown to {results_dir / f'final_results_{split}.md'}")

    # Failure Analysis: Top 10 helped & top 10 hurt
    champ = "E8 LambdaMART ToT" if "E8 LambdaMART ToT" in per_query_ndcgs else ("E9 Full System" if "E9 Full System" in per_query_ndcgs else "E4 BM25+BGE-M3 Fixed")
    base = "E1 BM25" if "E1 BM25" in per_query_ndcgs else "E2 MiniLM"

    if champ in per_query_ndcgs and base in per_query_ndcgs:
        deltas = []
        for qid in qrels:
            d_ndcg = per_query_ndcgs[champ][qid] - per_query_ndcgs[base][qid]
            deltas.append((qid, d_ndcg, per_query_ranks[base][qid], per_query_ranks[champ][qid]))

        deltas.sort(key=lambda x: x[1], reverse=True)
        top_helped = deltas[:10]
        top_hurt = deltas[-10:]

        fail_lines = [
            f"# Query Failure and Success Case Analysis ({champ} vs {base})",
            "",
            "## 1. Top 10 Queries Most Helped by Upgraded System",
            "| Query ID | Delta NDCG | Base Rank | Upgraded Rank | Linguistic Characteristics & Analysis |",
            "| :--- | :---: | :---: | :---: | :--- |"
        ]

        for qid, diff, r_base, r_upg in top_helped:
            q_obj = queries_dict.get(qid, {})
            txt = f"{q_obj.get('title', '')} {q_obj.get('text', '')}"
            char_note = analyze_query_characteristics(txt)
            fail_lines.append(f"| {qid} | +{diff:.4f} | {r_base:.0f} | {r_upg:.0f} | {char_note} |")

        fail_lines.append("\n## 2. Top 10 Queries Most Hurt by Upgraded System")
        fail_lines.append("| Query ID | Delta NDCG | Base Rank | Upgraded Rank | Linguistic Characteristics & Analysis |")
        fail_lines.append("| :--- | :---: | :---: | :---: | :--- |")

        for qid, diff, r_base, r_upg in top_hurt:
            q_obj = queries_dict.get(qid, {})
            txt = f"{q_obj.get('title', '')} {q_obj.get('text', '')}"
            char_note = analyze_query_characteristics(txt)
            fail_lines.append(f"| {qid} | {diff:+.4f} | {r_base:.0f} | {r_upg:.0f} | {char_note} |")

        fail_content = "\n".join(fail_lines)
        with open(results_dir / f"failure_analysis_{split}.md", "w", encoding="utf-8") as f:
            f.write(fail_content)
        print(f"Saved failure analysis to {results_dir / f'failure_analysis_{split}.md'}")

if __name__ == "__main__":
    generate_report("dev")

