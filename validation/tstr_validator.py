"""
Train on Synthetic, Test on Real (TSTR) Clinical Utility Validation Protocol
===========================================================================
Gold standard empirical validation:
1. TRTR (Train Real, Test Real): Baseline upper bound trained on real patient data.
2. TSTR (Train Synthetic, Test Real): Downstream models trained strictly on synthetic data,
   evaluated against the IDENTICAL held-out real test set.
3. Quantifies Utility Gap: AUC(TRTR) - AUC(TSTR) across differential privacy budgets.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from validation.utility_evaluator import ClinicalUtilityEvaluator


class TSTRValidator:
    """
    Executes the TSTR clinical utility validation protocol across multiple downstream classifiers.
    Seamlessly wraps ClinicalUtilityEvaluator.
    """
    def __init__(self, target_col: str = "cvd_risk", random_state: int = 42):
        self.target_col = target_col
        self.random_state = random_state
        self.evaluator = ClinicalUtilityEvaluator(random_state=random_state)

    def evaluate_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_type: str = "gradient_boosting"
    ) -> Dict[str, float]:
        """Trains a classifier on (X_train, y_train) and evaluates on (X_test, y_test)."""
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, brier_score_loss
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        if model_type == "gradient_boosting":
            clf = HistGradientBoostingClassifier(random_state=self.random_state, max_iter=100)
        elif model_type == "random_forest":
            clf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, max_depth=8)
        else:
            clf = LogisticRegression(random_state=self.random_state, max_iter=500)

        clf.fit(X_train_scaled, y_train)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        brier = brier_score_loss(y_test, probs)

        return {
            "accuracy": round(float(acc), 4),
            "roc_auc": round(float(auc), 4),
            "f1_score": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "brier_score": round(float(brier), 4)
        }

    def run_protocol(
        self,
        train_real_df: pd.DataFrame,
        test_real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame,
        model_name: str = "Synthesizer"
    ) -> Dict[str, Any]:
        """
        Runs comprehensive TRTR vs TSTR protocol on Real and Synthetic datasets.
        """
        res_gb = self.evaluator.evaluate_classification_tstr(
            train_real_df, test_real_df, synthetic_df,
            target_col=self.target_col,
            classifier_name="gradient_boosting"
        )
        res_rf = self.evaluator.evaluate_classification_tstr(
            train_real_df, test_real_df, synthetic_df,
            target_col=self.target_col,
            classifier_name="random_forest"
        )
        res_lr = self.evaluator.evaluate_classification_tstr(
            train_real_df, test_real_df, synthetic_df,
            target_col=self.target_col,
            classifier_name="logistic_regression"
        )

        trtr_auc = res_gb["trtr_baseline"]["roc_auc"]
        tstr_auc = res_gb["tstr_synthetic"]["roc_auc"]
        utility_gap = res_gb["utility_gap_auc"]
        relative_pct = res_gb["relative_utility_pct"]

        detailed = {
            "gradient_boosting": {
                "trtr_baseline_evaluated": res_gb["trtr_baseline"],
                "tstr_synthetic_evaluated": res_gb["tstr_synthetic"]
            },
            "random_forest": {
                "trtr_baseline_evaluated": res_rf["trtr_baseline"],
                "tstr_synthetic_evaluated": res_rf["tstr_synthetic"]
            },
            "logistic_regression": {
                "trtr_baseline_evaluated": res_lr["trtr_baseline"],
                "tstr_synthetic_evaluated": res_lr["tstr_synthetic"]
            }
        }

        return {
            "model_name": model_name,
            "trtr_baseline_auc": trtr_auc,
            "tstr_synthetic_auc": tstr_auc,
            "utility_gap_auc": utility_gap,
            "relative_utility_pct": relative_pct,
            "detailed_models": detailed,
            "gradient_boosting": res_gb,
            "random_forest": res_rf,
            "logistic_regression": res_lr
        }
