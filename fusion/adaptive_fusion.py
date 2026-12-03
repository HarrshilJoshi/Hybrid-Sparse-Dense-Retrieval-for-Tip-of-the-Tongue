import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from configs.config_loader import get_config
from eval.evaluator import compute_single_query_metrics, evaluate_run, load_qrels, paired_bootstrap_test
from fusion.rrf_fusion import weighted_rrf_fusion

# Hedge and negation lexicons
from src.features import HEDGE_LEXICON, NEGATION_REGEX, count_hedges, has_negation

def compute_distribution_stats(scores: List[float], top_n: int = 20) -> Dict[str, float]:
    """Computes mean, std, top-3 scores, and entropy of softmax normalized scores."""
    if not scores:
        return {
            "top1": 0.0, "top2": 0.0, "top3": 0.0,
            "gap": 0.0, "mean": 0.0, "std": 0.0, "entropy": 0.0
        }
    arr = np.array(scores[:top_n], dtype=np.float64)
    top1 = float(arr[0]) if len(arr) > 0 else 0.0
    top2 = float(arr[1]) if len(arr) > 1 else top1
    top3 = float(arr[2]) if len(arr) > 2 else top2
    gap = top1 - top2
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr)) if len(arr) > 1 else 0.0

    # Softmax entropy
    shifted = arr - np.max(arr)
    exp_scores = np.exp(shifted)
    probs = exp_scores / (np.sum(exp_scores) + 1e-9)
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

    return {
        "top1": top1, "top2": top2, "top3": top3,
        "gap": gap, "mean": mean_val, "std": std_val, "entropy": entropy
    }

def extract_rich_query_features(
    query_obj: Dict[str, Any],
    bm25_list: List[Tuple[str, float]],
    dense_list: List[Tuple[str, float]]
) -> Dict[str, float]:
    """
    Extracts comprehensive query uncertainty and retrieval distribution features.
    """
    title = (query_obj.get("title") or "").strip()
    text = (query_obj.get("text") or "").strip()
    full_text = f"{title} {text}".strip()

    # 1. Text Uncertainty Features
    words = full_text.split()
    word_count = len(words)
    hedge_cnt = count_hedges(full_text)
    neg_present = has_negation(full_text)
    neg_matches = len(NEGATION_REGEX.findall(full_text))

    uncertainty_feats = {
        "word_count": float(word_count),
        "hedge_count": float(hedge_cnt),
        "hedge_density": float(hedge_cnt / max(word_count, 1)),
        "negation_present": float(neg_present),
        "negation_count": float(neg_matches),
    }

    # 2. Score Distribution & Confidence Features
    b_scores = [s for _, s in bm25_list]
    d_scores = [s for _, s in dense_list]

    b_stats = compute_distribution_stats(b_scores, top_n=20)
    d_stats = compute_distribution_stats(d_scores, top_n=20)

    # 3. Agreement & Overlap
    b_top20 = set([d for d, _ in bm25_list[:20]])
    d_top20 = set([d for d, _ in dense_list[:20]])
    union_len = len(b_top20 | d_top20)
    jaccard_top20 = len(b_top20 & d_top20) / union_len if union_len > 0 else 0.0

    b_top1_doc = bm25_list[0][0] if bm25_list else None
    d_top1_doc = dense_list[0][0] if dense_list else None
    top1_agree = 1.0 if (b_top1_doc and d_top1_doc and b_top1_doc == d_top1_doc) else 0.0

    # Relative normalized confidence gap
    b_conf = b_stats["gap"] / (b_stats["std"] + 1e-6)
    d_conf = d_stats["gap"] / (d_stats["std"] + 1e-6)
    rel_conf_diff = d_conf - b_conf

    retrieval_feats = {
        "bm25_top1": b_stats["top1"],
        "bm25_top2": b_stats["top2"],
        "bm25_gap": b_stats["gap"],
        "bm25_mean": b_stats["mean"],
        "bm25_std": b_stats["std"],
        "bm25_entropy": b_stats["entropy"],
        "dense_top1": d_stats["top1"],
        "dense_top2": d_stats["top2"],
        "dense_gap": d_stats["gap"],
        "dense_mean": d_stats["mean"],
        "dense_std": d_stats["std"],
        "dense_entropy": d_stats["entropy"],
        "top20_jaccard": float(jaccard_top20),
        "top1_agree": float(top1_agree),
        "rel_conf_diff": float(rel_conf_diff)
    }

    all_feats = {}
    all_feats.update(uncertainty_feats)
    all_feats.update(retrieval_feats)
    return all_feats

class AdaptiveFusionExperiment:
    """
    Executes E8b enhanced adaptive fusion benchmark:
    - Compares Decision Tree, Random Forest, Gradient Boosting
    - Compares uncertainty-only, retrieval-only, combined feature sets
    - Benchmarks strictly against tuned fixed-weighted RRF baseline.
    """

    FEATURE_SETS = {
        "uncertainty_only": [
            "word_count", "hedge_count", "hedge_density", "negation_present", "negation_count"
        ],
        "retrieval_only": [
            "bm25_top1", "bm25_top2", "bm25_gap", "bm25_mean", "bm25_std", "bm25_entropy",
            "dense_top1", "dense_top2", "dense_gap", "dense_mean", "dense_std", "dense_entropy",
            "top20_jaccard", "top1_agree", "rel_conf_diff"
        ],
        "combined": [
            "word_count", "hedge_count", "hedge_density", "negation_present", "negation_count",
            "bm25_top1", "bm25_top2", "bm25_gap", "bm25_mean", "bm25_std", "bm25_entropy",
            "dense_top1", "dense_top2", "dense_gap", "dense_mean", "dense_std", "dense_entropy",
            "top20_jaccard", "top1_agree", "rel_conf_diff"
        ]
    }

    def __init__(self, k_val: int = 10, seed: int = 42):
        self.k_val = k_val
        self.seed = seed

    def get_model(self, model_name: str):
        if model_name == "decision_tree":
            return DecisionTreeRegressor(max_depth=3, random_state=self.seed)
        elif model_name == "random_forest":
            return RandomForestRegressor(n_estimators=100, max_depth=4, random_state=self.seed)
        elif model_name == "gradient_boosting":
            return GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=self.seed)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def evaluate_cv(
        self,
        features_dict: Dict[str, Dict[str, float]],
        oracle_alphas: Dict[str, float],
        bm25_runs: Dict[str, List[Tuple[str, float]]],
        dense_runs: Dict[str, List[Tuple[str, float]]],
        qrels: Dict[str, str],
        model_name: str = "gradient_boosting",
        feature_set_name: str = "combined",
        n_splits: int = 5
    ) -> Dict[str, Any]:
        """Runs 5-fold cross-validation predicting per-query alpha(q)."""
        qids = sorted(qrels.keys(), key=lambda x: int(x) if x.isdigit() else x)
        feat_cols = self.FEATURE_SETS[feature_set_name]

        X_list = []
        y_list = []
        retrievable_mask = []

        for qid in qids:
            f = features_dict[qid]
            X_list.append([f[col] for col in feat_cols])
            y_list.append(oracle_alphas.get(qid, 0.5))

            # Gold in candidate pool?
            gold_id = qrels[qid]
            b_docs = set([d for d, _ in bm25_runs.get(qid, [])])
            d_docs = set([d for d, _ in dense_runs.get(qid, [])])
            retrievable_mask.append((gold_id in b_docs) or (gold_id in d_docs))

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.float32)
        retrievable = np.array(retrievable_mask, dtype=bool)

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        oof_alphas = np.zeros(len(qids), dtype=np.float32)

        for train_idx, val_idx in kf.split(X):
            # Train only on retrievable queries
            train_mask = train_idx[retrievable[train_idx]]
            X_tr, y_tr = X[train_mask], y[train_mask]
            X_val = X[val_idx]

            model = self.get_model(model_name)
            model.fit(X_tr, y_tr)
            preds = np.clip(model.predict(X_val), 0.0, 1.0)
            oof_alphas[val_idx] = preds

        # Execute weighted RRF with predicted alphas
        pred_alphas_dict = {qid: float(oof_alphas[idx]) for idx, qid in enumerate(qids)}
        fused_run = weighted_rrf_fusion(bm25_runs, dense_runs, k=self.k_val, alpha=pred_alphas_dict)
        means, per_q, _ = evaluate_run(fused_run, qrels)

        return {
            "model": model_name,
            "feature_set": feature_set_name,
            "means": means,
            "per_query_ndcg": per_q["ndcg@1000"],
            "predicted_alphas": pred_alphas_dict
        }

