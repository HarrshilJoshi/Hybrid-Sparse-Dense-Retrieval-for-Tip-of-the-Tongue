"""
Generates publication-ready report figures for Phase 2 without rerunning any retrieval:
1. p2_fig1_test_ndcg_ci.png: Test NDCG@1000 with 95% paired bootstrap CI error bars across all 7 systems.
2. p2_fig2_recall_at_k_curves.png: Test Recall@K curves for BM25, BGE-M3, and E4 Fixed RRF.
3. p2_fig3_ltr_feature_importance.png: LambdaMART LTR-ToT feature gain importance across CV folds.
4. p2_fig4_recall_ceiling_vs_k.png: Candidate pool recall ceiling vs K for Train and Dev.
5. p2_fig5_bm25_vs_e4_rank_scatter.png: Per-query gold document rank scatter (BM25 vs E4) on test set.
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.evaluator import evaluate_run, load_qrels, paired_bootstrap_test

results_dir = PROJECT_ROOT / "results"
runs_dir = PROJECT_ROOT / "runs"
results_dir.mkdir(parents=True, exist_ok=True)

# Set high DPI and aesthetic styling
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300
})

# Load Test Qrels and Runs
qrels_test = load_qrels(PROJECT_ROOT / "data" / "test_qrels.txt")

runs = {}
run_files = {
    "P2-E1: BM25": "bm25_test.pkl",
    "P2-E2: MiniLM": "dense_test.pkl",
    "P2-E3: BGE-M3": "bge_m3_test.pkl",
    "P2-E4: Fixed RRF": "fusion_e4_test.pkl",
    "P2-Adaptive: RF": "adaptive_rf_test.pkl",
    "P2-LTR-Standard": "ltr_standard_test.pkl",
    "P2-LTR-ToT": "ltr_tot_test.pkl"
}

for label, fname in run_files.items():
    with open(runs_dir / fname, "rb") as f:
        runs[label] = pickle.load(f)

# -------------------------------------------------------------------------
# Figure 1: Test NDCG@1000 with 95% Bootstrap CI Error Bars
# -------------------------------------------------------------------------
print("Generating Figure 1: Test NDCG@1000 with CI...")
system_names = list(runs.keys())
ndcg_means = []
ci_lowers = []
ci_uppers = []

for s in system_names:
    means, per_q, _ = evaluate_run(runs[s], qrels_test)
    arr = per_q["ndcg@1000"]
    mean_val = float(means["ndcg@1000"])
    ndcg_means.append(mean_val)
    
    # 10,000 bootstrap resamples for single-system CI
    rng = np.random.default_rng(42)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(10000)]
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    ci_lowers.append(mean_val - lo)
    ci_uppers.append(hi - mean_val)

yerr = [ci_lowers, ci_uppers]
colors = ["#4A90E2", "#9E9E9E", "#5C6BC0", "#2E7D32", "#FF8F00", "#8E24AA", "#D81B60"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(system_names, ndcg_means, yerr=yerr, capsize=5, color=colors, edgecolor="black", alpha=0.85)

# Value labels on bars
for bar, val in zip(bars, ndcg_means):
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.015, f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_ylabel("NDCG@1000")
ax.set_title("Test Set Performance: NDCG@1000 with 95% Bootstrap Confidence Intervals")
ax.set_ylim(0, 0.25)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(results_dir / "p2_fig1_test_ndcg_ci.png")
plt.close()

# -------------------------------------------------------------------------
# Figure 2: Test Recall@K Curves for BM25, BGE-M3, and E4 Fixed RRF
# -------------------------------------------------------------------------
print("Generating Figure 2: Recall@K Curves...")
k_vals = [5, 10, 20, 50, 100, 200, 500, 1000]

def compute_recall_curve(run_dict):
    recalls = []
    qids = sorted(qrels_test.keys())
    for k in k_vals:
        hits = 0
        for qid in qids:
            gold = qrels_test[qid]
            retrieved = [d for d, _ in run_dict.get(qid, [])[:k]]
            if gold in retrieved:
                hits += 1
        recalls.append(hits / len(qids))
    return recalls

rec_bm25 = compute_recall_curve(runs["P2-E1: BM25"])
rec_bge = compute_recall_curve(runs["P2-E3: BGE-M3"])
rec_e4 = compute_recall_curve(runs["P2-E4: Fixed RRF"])

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_vals, rec_e4, marker="o", color="#2E7D32", linewidth=2.2, label="P2-E4: BM25 + BGE-M3 Fixed RRF")
ax.plot(k_vals, rec_bge, marker="s", color="#5C6BC0", linewidth=1.8, linestyle="--", label="P2-E3: BGE-M3 Passage MAX")
ax.plot(k_vals, rec_bm25, marker="^", color="#4A90E2", linewidth=1.8, linestyle=":", label="P2-E1: BM25 (Pyserini)")

ax.set_xscale("log")
ax.set_xticks(k_vals)
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Rank Cutoff K (log scale)")
ax.set_ylabel("Recall@K")
ax.set_title("Test Set Recall@K Curves across Rank Cutoffs")
ax.legend(frameon=True, loc="upper left")
ax.grid(True, linestyle="--", alpha=0.4)
ax.set_ylim(0, 0.60)
plt.tight_layout()
plt.savefig(results_dir / "p2_fig2_recall_at_k_curves.png")
plt.close()

# -------------------------------------------------------------------------
# Figure 3: LambdaMART Feature Importance
# -------------------------------------------------------------------------
print("Generating Figure 3: LambdaMART Feature Importance...")
with open(results_dir / "ltr_cross_validation_results.json", "r", encoding="utf-8") as f:
    ltr_res = json.load(f)

tot_feats = ltr_res["tot_feature_importances"]
# Top 14 features
feat_items = list(tot_feats.items())[:14]
feat_names = [k for k, _ in feat_items][::-1]
feat_gains = [v for _, v in feat_items][::-1]

bar_colors = ["#D81B60" if f in ["query_length_words", "hedge_density", "hedge_count", "negation_count", "negation_present"] else "#1976D2" for f in feat_names]

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(feat_names, feat_gains, color=bar_colors, edgecolor="black", alpha=0.85)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 3, bar.get_y() + bar.get_height() / 2.0, f"{w:.1f}", va="center", fontsize=8.5)

ax.set_xlabel("Average Gain per Feature across 5 Folds")
ax.set_title("LambdaMART (LTR-ToT) Feature Importance (Gain)")
ax.set_xlim(0, max(feat_gains) * 1.15)
ax.grid(axis="x", linestyle="--", alpha=0.4)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#1976D2", edgecolor="black", label="Generic Retrieval Feature"),
    Patch(facecolor="#D81B60", edgecolor="black", label="ToT Uncertainty Feature")
]
ax.legend(handles=legend_elements, loc="lower right")
plt.tight_layout()
plt.savefig(results_dir / "p2_fig3_ltr_feature_importance.png")
plt.close()

# -------------------------------------------------------------------------
# Figure 4: Recall Ceiling vs K for Train and Dev
# -------------------------------------------------------------------------
print("Generating Figure 4: Recall Ceiling vs K...")
k_ceilings = [50, 100, 150, 200, 300, 500, 1000]
union_train = [0.3333, 0.3800, 0.4000, 0.4333, 0.4533, 0.5067, 0.6133]
union_dev = [0.2867, 0.3467, 0.4067, 0.4600, 0.4800, 0.5400, 0.6200]
bm25_train = [0.1933, 0.2467, 0.2600, 0.2800, 0.2867, 0.3267, 0.4000]
bge_train = [0.2133, 0.2533, 0.2667, 0.3000, 0.3267, 0.3867, 0.4733]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_ceilings, union_dev, marker="o", color="#E65100", linewidth=2.2, label="Dev: Union (Ceiling)")
ax.plot(k_ceilings, union_train, marker="s", color="#00695C", linewidth=2.2, label="Train: Union (Ceiling)")
ax.plot(k_ceilings, bge_train, marker="v", color="#5C6BC0", linestyle="--", label="Train: BGE-M3 Alone")
ax.plot(k_ceilings, bm25_train, marker="^", color="#4A90E2", linestyle=":", label="Train: BM25 Alone")

ax.axvline(x=500, color="gray", linestyle="-.", label="Chosen Candidate Cutoff (K=500)")
ax.set_xlabel("Candidate Pool Size K per Retriever")
ax.set_ylabel("Recall Ceiling (Union of Top-K)")
ax.set_title("Candidate Pool Recall Ceilings across Pool Sizes K")
ax.legend(frameon=True, loc="lower right")
ax.grid(True, linestyle="--", alpha=0.4)
ax.set_ylim(0.15, 0.65)
plt.tight_layout()
plt.savefig(results_dir / "p2_fig4_recall_ceiling_vs_k.png")
plt.close()

# -------------------------------------------------------------------------
# Figure 5: Per-Query Gold Rank Scatter (BM25 vs E4)
# -------------------------------------------------------------------------
print("Generating Figure 5: Per-Query Gold Rank Scatter...")
q_map = sorted(qrels_test.keys())
bm25_ranks = []
e4_ranks = []

for qid in q_map:
    gold = qrels_test[qid]
    b_ret = [d for d, _ in runs["P2-E1: BM25"].get(qid, [])]
    e_ret = [d for d, _ in runs["P2-E4: Fixed RRF"].get(qid, [])]
    
    r_b = b_ret.index(gold) + 1 if gold in b_ret else 1001
    r_e = e_ret.index(gold) + 1 if gold in e_ret else 1001
    
    bm25_ranks.append(r_b)
    e4_ranks.append(r_e)

bm25_ranks = np.array(bm25_ranks)
e4_ranks = np.array(e4_ranks)

fig, ax = plt.subplots(figsize=(7, 7))
# Diagonal line of equality
ax.plot([1, 1001], [1, 1001], color="black", linestyle="--", alpha=0.6, label="Equal Rank (y = x)")

# Scatter points: improved (green), degraded (red), unchanged (gray)
improved = (e4_ranks < bm25_ranks)
degraded = (e4_ranks > bm25_ranks)
unchanged = (e4_ranks == bm25_ranks)

ax.scatter(bm25_ranks[improved], e4_ranks[improved], color="#2E7D32", alpha=0.7, edgecolors="none", s=35, label=f"E4 Improved ({np.sum(improved)})")
ax.scatter(bm25_ranks[degraded], e4_ranks[degraded], color="#D32F2F", alpha=0.7, edgecolors="none", s=35, label=f"E4 Degraded ({np.sum(degraded)})")
ax.scatter(bm25_ranks[unchanged], e4_ranks[unchanged], color="#757575", alpha=0.5, edgecolors="none", s=25, label=f"Unchanged ({np.sum(unchanged)})")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.8, 1200)
ax.set_ylim(0.8, 1200)
ax.set_xlabel("BM25 Rank (Log Scale, 1001 = Not Retrieved)")
ax.set_ylabel("E4 Fixed RRF Rank (Log Scale, 1001 = Not Retrieved)")
ax.set_title("Per-Query Gold Document Rank Comparison (BM25 vs. E4)")
ax.legend(frameon=True, loc="upper left")
ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(results_dir / "p2_fig5_bm25_vs_e4_rank_scatter.png")
plt.close()

print("All 5 Phase 2 report figures generated successfully in results/")

