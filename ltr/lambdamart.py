import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

from configs.config_loader import get_config
from eval.evaluator import compute_single_query_metrics, evaluate_run, paired_bootstrap_test, write_trec_run
from ltr.dataset import LTRDatasetBuilder, STANDARD_FEATURE_NAMES, TOT_FEATURE_NAMES

class LambdaMARTRanker:
    """
    Document-level LambdaMART reranker using LightGBM.
    Supports LTR-standard (generic retrieval features) and LTR-ToT (+ uncertainty features).
    """

    def __init__(
        self,
        variant: Literal["standard", "tot"] = "tot",
        learning_rate: float = 0.03,
        n_estimators: int = 100,
        num_leaves: int = 15,
        min_data_in_leaf: int = 20,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        seed: int = 42
    ):
        self.variant = variant
        self.feature_names = STANDARD_FEATURE_NAMES if variant == "standard" else TOT_FEATURE_NAMES
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.seed = seed
        self.model = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: List[int],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        groups_val: Optional[List[int]] = None,
        early_stopping_rounds: int = 15
    ) -> "LambdaMARTRanker":
        """Fits LGBMRanker with objective='lambdarank'."""
        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_data_in_leaf,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            subsample_freq=1,
            random_state=self.seed,
            n_jobs=-1,
            importance_type="gain",
            verbose=-1
        )

        eval_set = None
        eval_group = None
        callbacks = []

        if X_val is not None and y_val is not None and groups_val is not None:
            eval_set = [(X_val, y_val)]
            eval_group = [groups_val]
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

        self.model.fit(
            X_train,
            y_train,
            group=groups_train,
            eval_set=eval_set,
            eval_group=eval_group,
            callbacks=callbacks
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model is not fitted yet!")
        return self.model.predict(X)

    def get_feature_importances(self) -> Dict[str, float]:
        """Returns feature importance (gain) sorted descending."""
        if self.model is None:
            raise ValueError("Model is not fitted yet!")
        importances = self.model.feature_importances_
        res = {name: float(imp) for name, imp in zip(self.feature_names, importances)}
        return dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

    def rank_candidates(
        self,
        candidate_ids: List[str],
        features: np.ndarray,
        max_k: int = 1000
    ) -> List[Tuple[str, float]]:
        """Reranks candidate doc IDs for a single query."""
        scores = self.predict(features)
        ranked = list(zip(candidate_ids, [float(s) for s in scores]))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:max_k]

def run_cross_validated_ltr(
    queries_data: List[Dict[str, Any]],
    qrels: Dict[str, str],
    bm25_runs: Dict[str, List[Tuple[str, float]]],
    dense_runs: Dict[str, List[Tuple[str, float]]],
    builder: LTRDatasetBuilder,
    variant: Literal["standard", "tot"] = "tot",
    n_splits: int = 5,
    seed: int = 42,
    precomputed_data: Optional[Tuple[Dict[str, List[str]], Dict[str, np.ndarray], Dict[str, np.ndarray]]] = None
) -> Dict[str, Any]:
    """
    Evaluates LambdaMART via n-fold cross validation over query groups.
    Never leaks test queries.
    """
    qids = [str(q["id"]) for q in queries_data if str(q["id"]) in qrels]
    q_map = {str(q["id"]): q for q in queries_data}

    if precomputed_data is not None:
        per_query_candidates, per_query_X, per_query_y = precomputed_data
    else:
        # Extract all query data
        per_query_candidates = {}
        per_query_X = {}
        per_query_y = {}

        for qid in qids:
            q_obj = q_map[qid]
            text = f"{(q_obj.get('title') or '').strip()} {(q_obj.get('text') or '').strip()}".strip()
            b_list = bm25_runs.get(qid, [])
            d_list = dense_runs.get(qid, [])
            gold_id = qrels.get(qid)

            cands, X_std, X_tot, y = builder.build_features_for_query(
                qid=qid,
                query_text=text,
                bm25_list=b_list,
                dense_list=d_list,
                gold_doc_id=gold_id
            )

            per_query_candidates[qid] = cands
            per_query_X[qid] = X_std if variant == "standard" else X_tot
            per_query_y[qid] = y

    # K-Fold CV across Queries
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_runs: Dict[str, List[Tuple[str, float]]] = {}
    feature_importances_list = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(qids), 1):
        train_qids = [qids[i] for i in train_idx]
        val_qids = [qids[i] for i in val_idx]

        # Assemble train matrices
        X_tr_blocks, y_tr_blocks, grp_tr = [], [], []
        for qid in train_qids:
            if len(per_query_candidates[qid]) > 0:
                X_tr_blocks.append(per_query_X[qid])
                y_tr_blocks.append(per_query_y[qid])
                grp_tr.append(len(per_query_candidates[qid]))

        X_tr = np.vstack(X_tr_blocks)
        y_tr = np.concatenate(y_tr_blocks)

        # Assemble val matrices
        X_val_blocks, y_val_blocks, grp_val = [], [], []
        for qid in val_qids:
            if len(per_query_candidates[qid]) > 0:
                X_val_blocks.append(per_query_X[qid])
                y_val_blocks.append(per_query_y[qid])
                grp_val.append(len(per_query_candidates[qid]))

        X_val = np.vstack(X_val_blocks) if X_val_blocks else None
        y_val = np.concatenate(y_val_blocks) if y_val_blocks else None

        ranker = LambdaMARTRanker(variant=variant, seed=seed)
        ranker.fit(
            X_tr, y_tr, grp_tr,
            X_val=X_val, y_val=y_val, groups_val=grp_val,
            early_stopping_rounds=20
        )
        feature_importances_list.append(ranker.get_feature_importances())

        # Predict for validation queries
        for qid in val_qids:
            cands = per_query_candidates[qid]
            if not cands:
                oof_runs[qid] = []
                continue
            X_q = per_query_X[qid]
            ranked = ranker.rank_candidates(cands, X_q)
            oof_runs[qid] = ranked

    # Compute mean metrics across all OOF predictions
    means, per_q, _ = evaluate_run(oof_runs, qrels)

    # Average feature importances across folds
    feat_names = STANDARD_FEATURE_NAMES if variant == "standard" else TOT_FEATURE_NAMES
    avg_importances = {}
    for col in feat_names:
        avg_importances[col] = float(np.mean([fi.get(col, 0.0) for fi in feature_importances_list]))
    avg_importances = dict(sorted(avg_importances.items(), key=lambda x: x[1], reverse=True))

    return {
        "variant": variant,
        "means": means,
        "per_query_ndcg": per_q["ndcg@1000"],
        "runs": oof_runs,
        "feature_importances": avg_importances
    }

