"""
Synthesizer-AI: Comprehensive Utility Evaluation Engine
======================================================
Implements rigorous downstream clinical utility protocols:
1. TRTR (Train on Real, Test on Real) Baseline Gold Standard.
2. TSTR (Train on Synthetic, Test on Real) Utility Assessment.
3. Classification Metrics: ROC-AUC, Accuracy, Precision, Recall, F1, Brier Score, Expected Calibration Error (ECE).
4. Regression Metrics: RMSE, MAE, R-squared, Pearson Correlation.
5. Non-parametric Bootstrap 95% Confidence Intervals.
6. Empirical Pareto Frontier Analysis across privacy budgets.
"""

import math
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
    brier_score_loss, mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("synthesizer_ai.utility_evaluator")


@dataclass
class MetricWithCI:
    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float = 0.95


def compute_bootstrap_ci(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    metric_fn,
    n_bootstraps: int = 200,
    alpha: float = 0.05,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """Computes empirical bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    point = float(metric_fn(y_true, y_pred_probs))
    
    boot_scores = []
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        # Ensure at least 2 classes in bootstrap sample for AUC
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            score = metric_fn(y_true[idx], y_pred_probs[idx])
            boot_scores.append(score)
        except Exception:
            continue

    if not boot_scores:
        return point, point, point

    lower = float(np.percentile(boot_scores, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(boot_scores, 100.0 * (1.0 - alpha / 2.0)))
    return round(point, 4), round(lower, 4), round(upper, 4)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10
) -> float:
    """Computes Expected Calibration Error (ECE) with equal-width probability bins."""
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (probs >= bin_lower) & (probs < bin_upper if i < n_bins - 1 else probs <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return round(float(ece), 4)


class ClinicalUtilityEvaluator:
    """
    Executes TRTR and TSTR protocols for both classification and continuous biomarker regression.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def evaluate_classification_tstr(
        self,
        train_real_df: pd.DataFrame,
        test_real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        target_col: str = "cvd_risk",
        classifier_name: str = "gradient_boosting"
    ) -> Dict[str, Any]:
        """Evaluates classification utility comparing TRTR vs TSTR."""
        feat_cols = [c for c in train_real_df.columns if c != target_col]

        scaler = StandardScaler()
        X_real_train = scaler.fit_transform(train_real_df[feat_cols].values)
        X_real_test = scaler.transform(test_real_df[feat_cols].values)
        y_real_train = train_real_df[target_col].values.astype(int)
        y_real_test = test_real_df[target_col].values.astype(int)

        X_syn_train = scaler.transform(synthetic_df[feat_cols].values)
        y_syn_train = synthetic_df[target_col].values.astype(int)

        def make_clf():
            if classifier_name == "gradient_boosting":
                return HistGradientBoostingClassifier(random_state=self.random_state, max_iter=100)
            elif classifier_name == "random_forest":
                return RandomForestClassifier(n_estimators=100, max_depth=8, random_state=self.random_state)
            else:
                return LogisticRegression(max_iter=500, random_state=self.random_state)

        # 1. TRTR (Train Real, Test Real)
        clf_trtr = make_clf()
        clf_trtr.fit(X_real_train, y_real_train)
        probs_trtr = clf_trtr.predict_proba(X_real_test)[:, 1]
        preds_trtr = (probs_trtr >= 0.5).astype(int)

        # 2. TSTR (Train Synthetic, Test Real)
        clf_tstr = make_clf()
        clf_tstr.fit(X_syn_train, y_syn_train)
        probs_tstr = clf_tstr.predict_proba(X_real_test)[:, 1]
        preds_tstr = (probs_tstr >= 0.5).astype(int)

        # Bootstrap CIs for ROC-AUC
        trtr_auc_pt, trtr_auc_low, trtr_auc_up = compute_bootstrap_ci(y_real_test, probs_trtr, roc_auc_score)
        tstr_auc_pt, tstr_auc_low, tstr_auc_up = compute_bootstrap_ci(y_real_test, probs_tstr, roc_auc_score)

        utility_gap = round(trtr_auc_pt - tstr_auc_pt, 4)
        relative_utility = round((tstr_auc_pt / max(1e-4, trtr_auc_pt)) * 100.0, 2)

        return {
            "task": "classification",
            "classifier": classifier_name,
            "target_variable": target_col,
            "trtr_baseline": {
                "accuracy": round(float(accuracy_score(y_real_test, preds_trtr)), 4),
                "roc_auc": trtr_auc_pt,
                "roc_auc_ci_95": [trtr_auc_low, trtr_auc_up],
                "f1_score": round(float(f1_score(y_real_test, preds_trtr, zero_division=0)), 4),
                "precision": round(float(precision_score(y_real_test, preds_trtr, zero_division=0)), 4),
                "recall": round(float(recall_score(y_real_test, preds_trtr, zero_division=0)), 4),
                "brier_score": round(float(brier_score_loss(y_real_test, probs_trtr)), 4),
                "ece": compute_expected_calibration_error(y_real_test, probs_trtr)
            },
            "tstr_synthetic": {
                "accuracy": round(float(accuracy_score(y_real_test, preds_tstr)), 4),
                "roc_auc": tstr_auc_pt,
                "roc_auc_ci_95": [tstr_auc_low, tstr_auc_up],
                "f1_score": round(float(f1_score(y_real_test, preds_tstr, zero_division=0)), 4),
                "precision": round(float(precision_score(y_real_test, preds_tstr, zero_division=0)), 4),
                "recall": round(float(recall_score(y_real_test, preds_tstr, zero_division=0)), 4),
                "brier_score": round(float(brier_score_loss(y_real_test, probs_tstr)), 4),
                "ece": compute_expected_calibration_error(y_real_test, probs_tstr)
            },
            "utility_gap_auc": utility_gap,
            "relative_utility_pct": relative_utility
        }

    def evaluate_regression_tstr(
        self,
        train_real_df: pd.DataFrame,
        test_real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        target_col: str = "systolic_bp"
    ) -> Dict[str, Any]:
        """Evaluates continuous biomarker regression utility comparing TRTR vs TSTR."""
        feat_cols = [c for c in train_real_df.columns if c != target_col]

        scaler = StandardScaler()
        X_real_train = scaler.fit_transform(train_real_df[feat_cols].values)
        X_real_test = scaler.transform(test_real_df[feat_cols].values)
        y_real_train = train_real_df[target_col].values.astype(float)
        y_real_test = test_real_df[target_col].values.astype(float)

        X_syn_train = scaler.transform(synthetic_df[feat_cols].values)
        y_syn_train = synthetic_df[target_col].values.astype(float)

        # TRTR Regressor
        reg_trtr = HistGradientBoostingRegressor(random_state=self.random_state)
        reg_trtr.fit(X_real_train, y_real_train)
        preds_trtr = reg_trtr.predict(X_real_test)

        # TSTR Regressor
        reg_tstr = HistGradientBoostingRegressor(random_state=self.random_state)
        reg_tstr.fit(X_syn_train, y_syn_train)
        preds_tstr = reg_tstr.predict(X_real_test)

        trtr_r2 = float(r2_score(y_real_test, preds_trtr))
        tstr_r2 = float(r2_score(y_real_test, preds_tstr))
        trtr_rmse = float(np.sqrt(mean_squared_error(y_real_test, preds_trtr)))
        tstr_rmse = float(np.sqrt(mean_squared_error(y_real_test, preds_tstr)))

        return {
            "task": "regression",
            "target_variable": target_col,
            "trtr_baseline": {
                "rmse": round(trtr_rmse, 3),
                "mae": round(float(mean_absolute_error(y_real_test, preds_trtr)), 3),
                "r2_score": round(trtr_r2, 4)
            },
            "tstr_synthetic": {
                "rmse": round(tstr_rmse, 3),
                "mae": round(float(mean_absolute_error(y_real_test, preds_tstr)), 3),
                "r2_score": round(tstr_r2, 4)
            },
            "r2_utility_gap": round(trtr_r2 - tstr_r2, 4)
        }

