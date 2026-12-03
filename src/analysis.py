"""
Phase 7: Stratified Error Analysis (E9), Visualizations & Qualitative Case Studies.
Stratifies performance across:
  - Query Length Buckets (Short <=60, Medium 61-120, Long >120 words)
  - Hedge Count Buckets (0 hedges, 1-2 hedges, >=3 hedges)
  - Negation Present (Yes vs No)
  - Annotation Categories (plot, scene, negation, hedging, comparison_relative)

Generates:
  - Publication-quality Matplotlib figures in results/
  - Case study table of 5-6 queries with gold title & retrieved top-3 titles
  - Paired bootstrap statistical tests for key comparisons
"""
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config
from src.eval import compute_single_query_metrics, evaluate_run, load_qrels, paired_bootstrap_test
from src.features import count_hedges, has_negation
from src.fusion import linear_score_fusion, rrf_fusion, round_robin_merge

def load_run_pkl(pkl_path: Path) -> Dict[str, List[Tuple[str, float]]]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def load_queries_dict(jsonl_path: Path) -> Dict[str, Dict]:
    queries = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                queries[str(item["id"])] = item
    return queries

def build_doc_title_lookup(target_doc_ids: Set[str]) -> Dict[str, str]:
    """Streams corpus.jsonl to look up titles for specific doc_ids."""
    lookup = {}
    with open(config.CORPUS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item["doc_id"])
            if doc_id in target_doc_ids:
                lookup[doc_id] = item.get("page_title", f"Doc_{doc_id}")
                if len(lookup) >= len(target_doc_ids):
                    break
    return lookup

def run_phase_7_analysis():
    print("=" * 80)
    print("PHASE 7: STRATIFIED ANALYSIS (E9) & QUALITATIVE CASE STUDIES")
    print("=" * 80)

    # 1. Load DEV queries, qrels, and runs
    queries_dev = load_queries_dict(config.DEV_JSONL)
    qrels_dev = load_qrels(config.DEV_QRELS)
    qids = sorted(qrels_dev.keys(), key=lambda x: int(x))

    bm25_dev = load_run_pkl(config.RUNS_DIR / "bm25_dev.pkl")
    dense_dev = load_run_pkl(config.RUNS_DIR / "dense_dev.pkl")
    hybrid_linear_dev = load_run_pkl(config.RUNS_DIR / "fusion_linear_dev.pkl")  # alpha=0.6
    hybrid_rrf_dev = load_run_pkl(config.RUNS_DIR / "fusion_rrf_dev.pkl")        # k=10, alpha=0.5
    hybrid_rr_dev = load_run_pkl(config.RUNS_DIR / "fusion_roundrobin_dev.pkl")
    adaptive_e7_dev = load_run_pkl(config.RUNS_DIR / "adaptive_e7_dev.pkl") if (config.RUNS_DIR / "adaptive_e7_dev.pkl").exists() else None

    # Load Oracle data
    with open(config.RESULTS_DIR / "oracle_headroom.json", "r", encoding="utf-8") as f:
        oracle_data = json.load(f)["dev"]

    # Load Adaptive data
    with open(config.RESULTS_DIR / "adaptive_metrics.json", "r", encoding="utf-8") as f:
        adaptive_data = json.load(f)

    # Evaluate per-query metrics for systems
    system_runs = {
        "BM25": bm25_dev,
        "Dense": dense_dev,
        "Hybrid (Score Fusion)": hybrid_linear_dev,
        "Hybrid (RRF k=10)": hybrid_rrf_dev,
        "Hybrid (Round-Robin)": hybrid_rr_dev,
    }

    per_q_metrics = {}
    for sys_name, run_dict in system_runs.items():
        _, per_q, _ = evaluate_run(run_dict, qrels_dev)
        per_q_metrics[sys_name] = per_q

    # Add Oracle per-query
    oracle_per_q_ndcg = [max(oracle_data["per_query_curves"][qid].values()) for qid in qids]
    per_q_metrics["Oracle"] = {"ndcg@1000": np.array(oracle_per_q_ndcg)}

    # 2. Stratification Buckets Setup
    # Query length
    lengths = {qid: len(re.findall(r"\w+", f"{queries_dev[qid].get('title','')} {queries_dev[qid].get('text','')}")) for qid in qids}
    # Hedge counts
    hedges = {qid: count_hedges(f"{queries_dev[qid].get('title','')} {queries_dev[qid].get('text','')}") for qid in qids}
    # Negation
    negations = {qid: has_negation(f"{queries_dev[qid].get('title','')} {queries_dev[qid].get('text','')}") for qid in qids}

    # Annotation category presence
    annotations = {qid: queries_dev[qid].get("sentence_annotations", []) for qid in qids}
    has_plot = {}
    has_scene = {}
    has_neg_ann = {}
    has_hedge_ann = {}
    has_comparison = {}

    for qid in qids:
        ann_list = annotations[qid]
        p_flag = False
        s_flag = False
        n_flag = False
        h_flag = False
        c_flag = False
        for sent in ann_list:
            lbl = sent.get("labels", {})
            if lbl.get("hedging", False):
                h_flag = True
            if lbl.get("comparison_relative", False):
                c_flag = True
            mlbl = lbl.get("movie", {})
            if isinstance(mlbl, dict):
                if mlbl.get("plot", False):
                    p_flag = True
                if mlbl.get("scene", False):
                    s_flag = True
                if mlbl.get("negation", False):
                    n_flag = True
        has_plot[qid] = p_flag
        has_scene[qid] = s_flag
        has_neg_ann[qid] = n_flag
        has_hedge_ann[qid] = h_flag
        has_comparison[qid] = c_flag

    # Define slices
    slices = {
        "Query Length: Short (<=60 words)": [qid for qid in qids if lengths[qid] <= 60],
        "Query Length: Medium (61-120 words)": [qid for qid in qids if 60 < lengths[qid] <= 120],
        "Query Length: Long (>120 words)": [qid for qid in qids if lengths[qid] > 120],
        "Hedge Count: Zero (0 hedges)": [qid for qid in qids if hedges[qid] == 0],
        "Hedge Count: Moderate (1-2 hedges)": [qid for qid in qids if 1 <= hedges[qid] <= 2],
        "Hedge Count: High (>=3 hedges)": [qid for qid in qids if hedges[qid] >= 3],
        "Negation Present: Yes": [qid for qid in qids if negations[qid] == 1],
        "Negation Present: No": [qid for qid in qids if negations[qid] == 0],
        "Annotation: Plot Present": [qid for qid in qids if has_plot[qid]],
        "Annotation: Scene Present": [qid for qid in qids if has_scene[qid]],
        "Annotation: Negation Present": [qid for qid in qids if has_neg_ann[qid]],
        "Annotation: Hedging Present": [qid for qid in qids if has_hedge_ann[qid]],
        "Annotation: Comparison/Relative": [qid for qid in qids if has_comparison[qid]],
    }

    # 3. Stratified Metrics Computation
    stratified_table = []
    qid_to_idx = {qid: idx for idx, qid in enumerate(qids)}

    print("\n" + "=" * 115)
    print(f"{'Slice / Cohort':<35} | {'N':<4} | {'BM25':<7} | {'Dense':<7} | {'Hybrid':<7} | {'Oracle':<7} | {'R@100 (B/D/H)':<15} | {'R@1000 (B/D/H)':<15}")
    print("-" * 115)

    stratified_export = {}

    for slice_name, slice_qids in slices.items():
        if not slice_qids:
            continue
        indices = [qid_to_idx[q] for q in slice_qids]
        n_q = len(slice_qids)

        bm25_ndcg = float(np.mean(per_q_metrics["BM25"]["ndcg@1000"][indices]))
        dense_ndcg = float(np.mean(per_q_metrics["Dense"]["ndcg@1000"][indices]))
        hybrid_ndcg = float(np.mean(per_q_metrics["Hybrid (Score Fusion)"]["ndcg@1000"][indices]))
        oracle_ndcg = float(np.mean(per_q_metrics["Oracle"]["ndcg@1000"][indices]))

        b_r100 = float(np.mean(per_q_metrics["BM25"]["recall@100"][indices]))
        d_r100 = float(np.mean(per_q_metrics["Dense"]["recall@100"][indices]))
        h_r100 = float(np.mean(per_q_metrics["Hybrid (Score Fusion)"]["recall@100"][indices]))

        b_r1000 = float(np.mean(per_q_metrics["BM25"]["recall@1000"][indices]))
        d_r1000 = float(np.mean(per_q_metrics["Dense"]["recall@1000"][indices]))
        h_r1000 = float(np.mean(per_q_metrics["Hybrid (Score Fusion)"]["recall@1000"][indices]))

        # Bootstrap CI between Hybrid and BM25 on this slice
        if n_q >= 10:
            boot = paired_bootstrap_test(
                per_q_metrics["Hybrid (Score Fusion)"]["ndcg@1000"][indices],
                per_q_metrics["BM25"]["ndcg@1000"][indices],
                num_resamples=5000,
                seed=config.RANDOM_SEED
            )
            boot_diff = f"{boot['mean_diff']:+.4f} (p={boot['p_value']:.3f})"
        else:
            boot_diff = "N/A"

        stratified_export[slice_name] = {
            "num_queries": n_q,
            "bm25_ndcg": bm25_ndcg,
            "dense_ndcg": dense_ndcg,
            "hybrid_ndcg": hybrid_ndcg,
            "oracle_ndcg": oracle_ndcg,
            "recall100": {"bm25": b_r100, "dense": d_r100, "hybrid": h_r100},
            "recall1000": {"bm25": b_r1000, "dense": d_r1000, "hybrid": h_r1000},
            "hybrid_vs_bm25_boot": boot_diff
        }

        r100_str = f"{b_r100:.2f}/{d_r100:.2f}/{h_r100:.2f}"
        r1000_str = f"{b_r1000:.2f}/{d_r1000:.2f}/{h_r1000:.2f}"
        print(f"{slice_name:<35} | {n_q:<4} | {bm25_ndcg:<7.4f} | {dense_ndcg:<7.4f} | {hybrid_ndcg:<7.4f} | {oracle_ndcg:<7.4f} | {r100_str:<15} | {r1000_str:<15}")

    # 4. Generate Publication-Quality Visualizations
    print("\n--- 4. Generating Publication Plots ---")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # -------------------------------------------------------------
    # Figure 1: Overall System Comparison (E1 - E8)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    sys_labels = [
        "E1\nBM25", "E2\nDense", "E3 Score\nFusion", "E4 RRF\n(k=10)",
        "E5 Round\nRobin", "E7 Rule\nAdaptive", "E8 Learn\n(5F-CV)", "E6 Oracle\n(Upper Bnd)"
    ]
    ndcg_vals = [
        per_q_metrics["BM25"]["ndcg@1000"].mean(),
        per_q_metrics["Dense"]["ndcg@1000"].mean(),
        per_q_metrics["Hybrid (Score Fusion)"]["ndcg@1000"].mean(),
        per_q_metrics["Hybrid (RRF k=10)"]["ndcg@1000"].mean(),
        per_q_metrics["Hybrid (Round-Robin)"]["ndcg@1000"].mean(),
        adaptive_data["e7_rule_based"]["dev_metrics"]["ndcg@1000"],
        adaptive_data["e8_learned_5fold_cv"]["e8_main_text_only"]["dev_subset_ndcg"],
        np.mean(oracle_per_q_ndcg),
    ]
    colors = ['#4A7BB0', '#E5823B', '#5DA572', '#6FA8DC', '#B4A7D6', '#E06666', '#F6B26B', '#93C47D']

    bars = ax.bar(sys_labels, ndcg_vals, color=colors, edgecolor='black', width=0.6, alpha=0.9)
    ax.set_ylabel("NDCG@1000", fontsize=12, fontweight='bold')
    ax.set_title("TREC 2023 ToT Benchmark: Performance Comparison Across Systems (DEV Split)", fontsize=13, fontweight='bold', pad=15)
    ax.set_ylim(0, 0.22)
    ax.axhline(ndcg_vals[0], color='#4A7BB0', linestyle='--', linewidth=1.2, label='BM25 Baseline (0.1324)')
    ax.axhline(ndcg_vals[2], color='#5DA572', linestyle=':', linewidth=1.4, label='Best Fixed Hybrid (0.1490)')

    for bar, val in zip(bars, ndcg_vals):
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.004, f"{val:.4f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    fig1_path = config.RESULTS_DIR / "fig1_system_comparison.png"
    plt.savefig(fig1_path)
    plt.close()
    print(f"Saved Figure 1 to: {fig1_path}")

    # -------------------------------------------------------------
    # Figure 2: Stratified Analysis Breakdown
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

    # Panel A: Query Length
    ax_a = axes[0]
    len_cohorts = ["Short (<=60 words)", "Medium (61-120 words)", "Long (>120 words)"]
    len_bm25 = [stratified_export[f"Query Length: {c}"]["bm25_ndcg"] for c in len_cohorts]
    len_dense = [stratified_export[f"Query Length: {c}"]["dense_ndcg"] for c in len_cohorts]
    len_hybrid = [stratified_export[f"Query Length: {c}"]["hybrid_ndcg"] for c in len_cohorts]

    x = np.arange(len(len_cohorts))
    w = 0.25
    ax_a.bar(x - w, len_bm25, width=w, label="BM25", color='#4A7BB0')
    ax_a.bar(x, len_dense, width=w, label="Dense", color='#E5823B')
    ax_a.bar(x + w, len_hybrid, width=w, label="Hybrid", color='#5DA572')
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["Short (<=60)", "Medium (61-120)", "Long (>120)"], fontsize=10)
    ax_a.set_ylabel("NDCG@1000", fontsize=11, fontweight='bold')
    ax_a.set_title("(a) Performance by Query Length", fontsize=12, fontweight='bold')
    ax_a.legend(loc='upper right')

    # Panel B: Hedging Buckets
    ax_b = axes[1]
    hedge_cohorts = ["Zero (0 hedges)", "Moderate (1-2 hedges)", "High (>=3 hedges)"]
    h_bm25 = [stratified_export[f"Hedge Count: {c}"]["bm25_ndcg"] for c in hedge_cohorts]
    h_dense = [stratified_export[f"Hedge Count: {c}"]["dense_ndcg"] for c in hedge_cohorts]
    h_hybrid = [stratified_export[f"Hedge Count: {c}"]["hybrid_ndcg"] for c in hedge_cohorts]

    ax_b.bar(x - w, h_bm25, width=w, label="BM25", color='#4A7BB0')
    ax_b.bar(x, h_dense, width=w, label="Dense", color='#E5823B')
    ax_b.bar(x + w, h_hybrid, width=w, label="Hybrid", color='#5DA572')
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(hedge_cohorts, fontsize=10)
    ax_b.set_title("(b) Performance by Hedge Phrases", fontsize=12, fontweight='bold')
    ax_b.legend(loc='upper right')

    # Panel C: Negation & Annotations
    ax_c = axes[2]
    cat_cohorts = ["Negation: Yes", "Negation: No", "Scene Ann.", "Plot Ann."]
    c_bm25 = [
        stratified_export["Negation Present: Yes"]["bm25_ndcg"],
        stratified_export["Negation Present: No"]["bm25_ndcg"],
        stratified_export["Annotation: Scene Present"]["bm25_ndcg"],
        stratified_export["Annotation: Plot Present"]["bm25_ndcg"],
    ]
    c_dense = [
        stratified_export["Negation Present: Yes"]["dense_ndcg"],
        stratified_export["Negation Present: No"]["dense_ndcg"],
        stratified_export["Annotation: Scene Present"]["dense_ndcg"],
        stratified_export["Annotation: Plot Present"]["dense_ndcg"],
    ]
    c_hybrid = [
        stratified_export["Negation Present: Yes"]["hybrid_ndcg"],
        stratified_export["Negation Present: No"]["hybrid_ndcg"],
        stratified_export["Annotation: Scene Present"]["hybrid_ndcg"],
        stratified_export["Annotation: Plot Present"]["hybrid_ndcg"],
    ]
    xc = np.arange(len(cat_cohorts))
    ax_c.bar(xc - w, c_bm25, width=w, label="BM25", color='#4A7BB0')
    ax_c.bar(xc, c_dense, width=w, label="Dense", color='#E5823B')
    ax_c.bar(xc + w, c_hybrid, width=w, label="Hybrid", color='#5DA572')
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cat_cohorts, fontsize=9)
    ax_c.set_title("(c) Negation & Semantic Categories", fontsize=12, fontweight='bold')
    ax_c.legend(loc='upper right')

    plt.tight_layout()
    fig2_path = config.RESULTS_DIR / "fig2_stratified_analysis.png"
    plt.savefig(fig2_path)
    plt.close()
    print(f"Saved Figure 2 to: {fig2_path}")

    # -------------------------------------------------------------
    # Figure 3: Fixed vs. Oracle Headroom Curve
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    alphas = config.ALPHA_GRID
    dev_curve = [float(oracle_data["per_query_curves"][qid][str(a)]) for a in alphas for qid in qids]
    dev_curve_means = [np.mean([float(oracle_data["per_query_curves"][qid][str(a)]) for qid in qids]) for a in alphas]
    
    ax.plot(alphas, dev_curve_means, marker='o', color='#4A7BB0', linewidth=2.2, label='Fixed Weighted RRF Mean NDCG@1000')
    ax.axhline(np.mean(oracle_per_q_ndcg), color='#E06666', linestyle='--', linewidth=2.0, label=f'Oracle Upper Bound Mean (0.1791, +17.2%)')
    ax.axvline(0.6, color='#5DA572', linestyle=':', linewidth=1.8, label='Optimal Fixed Alpha (alpha* = 0.6)')

    ax.set_xlabel(r"Sparse Weight ($\alpha$)", fontsize=12, fontweight='bold')
    ax.set_ylabel("NDCG@1000", fontsize=12, fontweight='bold')
    ax.set_title("Fixed Fusion vs. Oracle Headroom on DEV Split", fontsize=13, fontweight='bold', pad=12)
    ax.set_xticks(alphas)
    ax.legend(loc='lower center', frameon=True)
    plt.tight_layout()
    fig3_path = config.RESULTS_DIR / "fig3_oracle_headroom_curve.png"
    plt.savefig(fig3_path)
    plt.close()
    print(f"Saved Figure 3 to: {fig3_path}")

    # -------------------------------------------------------------
    # 5. Case Study Selection & Deep Inspection
    # -------------------------------------------------------------
    print("\n--- 5. Selecting and Inspecting Qualitative Case Studies ---")
    bm25_ranks = {qid: per_q_metrics["BM25"]["gold_rank"][qid_to_idx[qid]] for qid in qids}
    dense_ranks = {qid: per_q_metrics["Dense"]["gold_rank"][qid_to_idx[qid]] for qid in qids}
    hybrid_ranks = {qid: per_q_metrics["Hybrid (Score Fusion)"]["gold_rank"][qid_to_idx[qid]] for qid in qids}

    # Query 1: Hybrid Wins over both single retrievers
    # BM25 rank > 10, Dense rank > 10, Hybrid rank <= 3
    q_hybrid_win = None
    for qid in qids:
        br, dr, hr = bm25_ranks[qid], dense_ranks[qid], hybrid_ranks[qid]
        if br > 10 and dr > 10 and hr <= 3:
            q_hybrid_win = qid
            break

    # Query 2: BM25 Wins (dense fails)
    # BM25 rank == 1, Dense rank > 100
    q_bm25_win = None
    for qid in qids:
        br, dr = bm25_ranks[qid], dense_ranks[qid]
        if br == 1 and dr > 100:
            q_bm25_win = qid
            break

    # Query 3: Dense Wins (BM25 fails)
    # Dense rank <= 3, BM25 rank > 100
    q_dense_win = None
    for qid in qids:
        br, dr = bm25_ranks[qid], dense_ranks[qid]
        if dr <= 3 and br > 100:
            q_dense_win = qid
            break

    # Query 4: Hybrid Fails / Single retriever harmed
    # BM25 rank == 1, Hybrid rank > 5
    q_hybrid_fail = None
    for qid in qids:
        br, hr = bm25_ranks[qid], hybrid_ranks[qid]
        if br == 1 and hr > 5:
            q_hybrid_fail = qid
            break

    # Query 5: Everything Fails
    # BM25 rank == inf, Dense rank == inf
    q_all_fail = None
    for qid in qids:
        br, dr = bm25_ranks[qid], dense_ranks[qid]
        if br > 1000 and dr > 1000:
            q_all_fail = qid
            break

    # Query 6: High Hedging Query
    q_high_hedge = None
    for qid in qids:
        if hedges[qid] >= 4 and hybrid_ranks[qid] <= 10:
            q_high_hedge = qid
            break

    case_qids = [
        ("Hybrid Synergistic Win", q_hybrid_win),
        ("BM25 Dominates (Dense Fails)", q_bm25_win),
        ("Dense Dominates (BM25 Fails)", q_dense_win),
        ("Hybrid Dilution Penalty", q_hybrid_fail),
        ("Total Retrieval Failure", q_all_fail),
        ("High Hedging Recovery", q_high_hedge),
    ]

    # Collect all needed docids to look up titles
    needed_docids = set()
    for _, qid in case_qids:
        if qid:
            needed_docids.add(qrels_dev[qid])
            needed_docids.update([d for d, _ in bm25_dev.get(qid, [])[:3]])
            needed_docids.update([d for d, _ in dense_dev.get(qid, [])[:3]])
            needed_docids.update([d for d, _ in hybrid_linear_dev.get(qid, [])[:3]])

    print(f"Looking up titles for {len(needed_docids)} unique documents in corpus...")
    doc_titles = build_doc_title_lookup(needed_docids)

    case_studies = []
    print("\n" + "=" * 95)
    print("QUALITATIVE CASE STUDY INSPECTION")
    print("=" * 95)

    for case_type, qid in case_qids:
        if not qid:
            continue
        q_obj = queries_dev[qid]
        gold_id = qrels_dev[qid]
        gold_title = doc_titles.get(gold_id, f"DocID_{gold_id}")

        bm25_top3 = [doc_titles.get(d, f"Doc_{d}") for d, _ in bm25_dev.get(qid, [])[:3]]
        dense_top3 = [doc_titles.get(d, f"Doc_{d}") for d, _ in dense_dev.get(qid, [])[:3]]
        hybrid_top3 = [doc_titles.get(d, f"Doc_{d}") for d, _ in hybrid_linear_dev.get(qid, [])[:3]]

        br = bm25_ranks[qid]
        dr = dense_ranks[qid]
        hr = hybrid_ranks[qid]

        br_str = f"Rank {int(br)}" if br <= 1000 else "Not in Top-1000"
        dr_str = f"Rank {int(dr)}" if dr <= 1000 else "Not in Top-1000"
        hr_str = f"Rank {int(hr)}" if hr <= 1000 else "Not in Top-1000"

        case_entry = {
            "case_type": case_type,
            "query_id": qid,
            "title": q_obj.get("title", ""),
            "text_snippet": q_obj.get("text", "")[:250].replace("\n", " "),
            "word_count": lengths[qid],
            "hedge_count": hedges[qid],
            "negation": bool(negations[qid]),
            "gold_doc_id": gold_id,
            "gold_title": gold_title,
            "ranks": {"BM25": br_str, "Dense": dr_str, "Hybrid": hr_str},
            "top3": {"BM25": bm25_top3, "Dense": dense_top3, "Hybrid": hybrid_top3}
        }
        case_studies.append(case_entry)

        print(f"\n[{case_type.upper()}] (Query ID: {qid})")
        print(f"  Title:        {case_entry['title']}")
        print(f"  Text:         {case_entry['text_snippet']}...")
        print(f"  Linguistic:   Length={case_entry['word_count']}w | Hedges={case_entry['hedge_count']} | Negation={case_entry['negation']}")
        print(f"  Gold Target:  '{gold_title}' (Doc ID: {gold_id})")
        print(f"  Ranks:        BM25: {br_str} | Dense: {dr_str} | Hybrid: {hr_str}")
        print(f"  BM25 Top-3:   {bm25_top3}")
        print(f"  Dense Top-3:  {dense_top3}")
        print(f"  Hybrid Top-3: {hybrid_top3}")

    # Export analysis artifacts
    analysis_export = {
        "stratified_breakdown": stratified_export,
        "case_studies": case_studies,
        "plot_paths": [str(fig1_path), str(fig2_path), str(fig3_path)]
    }

    out_json = config.RESULTS_DIR / "analysis_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(analysis_export, f, indent=2)
    print(f"\nSaved Phase 7 analysis data to: {out_json}")

    print("\n" + "=" * 80)
    print("PHASE 7 STRATIFIED ANALYSIS & CASE STUDIES COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    run_phase_7_analysis()
