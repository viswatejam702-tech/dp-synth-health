"""
Membership Inference Attack (MIA) & Empirical Privacy Auditor
=============================================================
Evaluates whether a generator memorizes and regurgitates real patient records:
1. Shadow Model Membership Inference Attack (Distinguishing D_train vs D_test).
2. Distance to Closest Record (DCR) & 5th-percentile proximity analysis.
3. Nearest Neighbor Distance Ratio (NNDR).
4. Attack Success Target: ~50.0% (Random Guessing) for provably private generators.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from validation.attack_lab import PrivacyAttackLab


class MembershipInferenceAttacker:
    """
    Simulates adversarial membership inference and memorization leakage attacks.
    Integrates with the unified PrivacyAttackLab.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.lab = PrivacyAttackLab(random_state=random_state)

    def compute_dcr_metrics(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        X_syn: np.ndarray
    ) -> Dict[str, float]:
        """
        Computes Distance to Closest Record (DCR) from synthetic records to training vs test sets.
        """
        # Create minimal synthetic dataframes for lab compatibility
        n_feats = X_train.shape[1]
        cols = [f"feat_{i}" for i in range(n_feats)]
        train_df = pd.DataFrame(X_train, columns=cols)
        test_df = pd.DataFrame(X_test, columns=cols)
        syn_df = pd.DataFrame(X_syn, columns=cols)

        res = self.lab.evaluate_dcr_nndr(train_df, test_df, syn_df, target_col="non_existent")
        return {
            "median_dcr_to_train": res["median_dcr_to_train"],
            "median_dcr_to_test": res["median_dcr_to_test"],
            "p5_min_distance_train": res["p5_dcr_to_train"],
            "p5_min_distance_test": res["p5_dcr_to_test"],
            "nndr_score": res["mean_nndr"],
            "memorization_bias_ratio": res["memorization_bias_ratio"]
        }

    def run_shadow_mia_attack(
        self,
        train_real_df: pd.DataFrame,
        test_real_df: pd.DataFrame,
        synthetic_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Executes a shadow classifier membership inference attack.
        """
        res = self.lab.evaluate_shadow_mia(train_real_df, test_real_df, synthetic_df)
        return {
            "attack_accuracy_mean": res["attack_accuracy"],
            "attack_roc_auc_mean": res["attack_roc_auc"],
            "attack_f1_mean": res["attack_f1"],
            "membership_advantage": res["membership_advantage"],
            "mia_attack_accuracy": res["attack_accuracy"],
            "mia_attack_auc": res["attack_roc_auc"],
            "mia_privacy_advantage": res["membership_advantage"],
            "shadow_models_evaluated": 1,
            "baseline_accuracy": 0.5000,
            "is_statistically_significant": bool(res["attack_roc_auc"] > 0.60)
        }
