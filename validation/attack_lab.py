"""
Synthesizer-AI: Empirical Privacy Attack Lab
============================================
Comprehensive adversarial evaluation suite for generative models.
Implements 7 empirical vulnerability assessments:
1. Shadow Model Membership Inference Attack (MIA).
2. Metric-Threshold Membership Inference Attack (Distance/Loss Threshold).
3. Distance to Closest Record (DCR) Distribution Analysis.
4. Nearest Neighbor Distance Ratio (NNDR) Analysis.
5. Attribute Inference Attack (Sensitive Biomarker Reconstruction).
6. Memorization & Exact Duplication Detection.
7. Canary Insertion & Extraction Leakage Experiment.

Scientific Invariant:
A low empirical attack score DOES NOT constitute mathematical proof of privacy.
Empirical attacks establish lower bounds on adversary capability under specific threat models,
whereas Differential Privacy (DP) guarantees worst-case upper bounds against all future adversaries.
"""

import math
import logging
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances as _euclidean_distances

def cdist(XA, XB, metric="euclidean"):
    """Pairwise Euclidean distance using scikit-learn without scipy dependency."""
    return _euclidean_distances(XA, XB)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
)
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("synthesizer_ai.attack_lab")


@dataclass
class ThreatModel:
    attack_name: str
    adversary_goal: str
    adversary_knowledge: str
    attack_mechanism: str
    baseline_success_metric: str
    limitations: str


THREAT_MODELS: Dict[str, ThreatModel] = {
    "shadow_mia": ThreatModel(
        attack_name="Shadow-Model Membership Inference",
        adversary_goal="Determine whether a specific patient record x was in the training set D_train.",
        adversary_knowledge="Black-box access to synthetic dataset D_syn and sample distribution.",
        attack_mechanism="Trains shadow classifiers on distance and density statistics to distinguish train vs test records.",
        baseline_success_metric="50.0% accuracy / 0.500 ROC-AUC (Random Guessing baseline).",
        limitations="Shadow models may underfit if synthetic generator output is small."
    ),
    "threshold_mia": ThreatModel(
        attack_name="Distance-Threshold Membership Inference",
        adversary_goal="Identify training members by nearest-neighbor distance thresholding.",
        adversary_knowledge="Record x and generated synthetic dataset D_syn.",
        attack_mechanism="Predicts member=1 if min_dist(x, D_syn) < threshold tau, calibrated on test non-members.",
        baseline_success_metric="50.0% accuracy (Balanced target prior).",
        limitations="Threshold selection requires access to a representative validation distribution."
    ),
    "attribute_inference": ThreatModel(
        attack_name="Attribute Inference Attack",
        adversary_goal="Reconstruct a sensitive omitted attribute (e.g., cvd_risk or hba1c) for known patient quasi-identifiers.",
        adversary_knowledge="Quasi-identifiers (age, gender, BMI, BP) and synthetic dataset D_syn.",
        attack_mechanism="Trains predictive model strictly on synthetic data D_syn to impute sensitive attribute on real records.",
        baseline_success_metric="Majority class prevalence / Zero-Rule baseline.",
        limitations="Utility-privacy tension: high synthetic utility often correlates with successful attribute reconstruction."
    ),
    "dcr_nndr": ThreatModel(
        attack_name="DCR & NNDR Proximity Disclosure",
        adversary_goal="Detect identical copies or dense clusters around individual real patients.",
        adversary_knowledge="Real dataset records and synthetic dataset records.",
        attack_mechanism="Computes Euclidean distance to 1st and 2nd nearest neighbors in normalized continuous space.",
        baseline_success_metric="DCR(train) approximately equals DCR(test) with no significant negative divergence.",
        limitations="DCR is sensitive to feature scaling and high-dimensional sparsity."
    ),
    "canary_leakage": ThreatModel(
        attack_name="Canary Insertion Leakage Experiment",
        adversary_goal="Extract high-entropy outlier patient records deliberately injected into training data.",
        adversary_knowledge="Full black-box query access to synthetic samples.",
        attack_mechanism="Injects unique synthetic canaries with distinct biomarker profiles into D_train, checks D_syn proximity.",
        baseline_success_metric="0% exact canary reconstruction / Euclidean distance to canary >= background distribution.",
        limitations="Simulates targeted outliers; may not capture typical patient inliers."
    )
}


class PrivacyAttackLab:
    """
    Unified Privacy Adversary Test Suite.
    Executes multiple attack strategies against a candidate generator.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def _normalize_features(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        target_col: str = "cvd_risk"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
        cols = [c for c in train_df.columns if c != target_col]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[cols].values)
        X_test = scaler.transform(test_df[cols].values)
        X_syn = scaler.transform(syn_df[cols].values)
        return X_train, X_test, X_syn, cols

    def evaluate_shadow_mia(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        target_col: str = "cvd_risk",
        n_shadow_models: int = 5
    ) -> Dict[str, Any]:
        """
        Executes a shadow-classifier membership inference attack.
        Extracts distance-to-synthetic and local density features for each patient.
        """
        X_train, X_test, X_syn, _ = self._normalize_features(train_df, test_df, syn_df, target_col)
        N_train, N_test = len(X_train), len(X_test)
        min_eval_size = min(N_train, N_test)

        # Balanced evaluation sample: members (1) and non-members (0)
        X_train_sub = X_train[:min_eval_size]
        X_test_sub = X_test[:min_eval_size]

        # Feature extraction for each real record: distance to closest synthetic records
        dists_train = cdist(X_train_sub, X_syn, metric="euclidean")
        dists_test = cdist(X_test_sub, X_syn, metric="euclidean")

        # Feature vectors: [min_dist, mean_dist, median_dist, std_dist, p10_dist]
        feats_train = np.column_stack([
            np.min(dists_train, axis=1),
            np.mean(dists_train, axis=1),
            np.median(dists_train, axis=1),
            np.std(dists_train, axis=1),
            np.percentile(dists_train, 10, axis=1)
        ])
        feats_test = np.column_stack([
            np.min(dists_test, axis=1),
            np.mean(dists_test, axis=1),
            np.median(dists_test, axis=1),
            np.std(dists_test, axis=1),
            np.percentile(dists_test, 10, axis=1)
        ])

        X_attack = np.vstack([feats_train, feats_test])
        y_attack = np.concatenate([np.ones(min_eval_size), np.zeros(min_eval_size)])

        # Split 50/50 for shadow training and attack validation
        rng = np.random.default_rng(self.random_state)
        indices = rng.permutation(len(X_attack))
        split = len(indices) // 2
        idx_train, idx_test = indices[:split], indices[split:]

        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=self.random_state)
        clf.fit(X_attack[idx_train], y_attack[idx_train])

        y_test_real = y_attack[idx_test]
        probs = clf.predict_proba(X_attack[idx_test])[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = float(accuracy_score(y_test_real, preds))
        auc = float(roc_auc_score(y_test_real, probs))
        f1 = float(f1_score(y_test_real, preds, zero_division=0))
        advantage = float(max(0.0, 2.0 * (acc - 0.5)))

        return {
            "threat_model": asdict(THREAT_MODELS["shadow_mia"]),
            "attack_accuracy": round(acc, 4),
            "attack_roc_auc": round(auc, 4),
            "attack_f1": round(f1, 4),
            "membership_advantage": round(advantage, 4),
            "baseline_accuracy": 0.5000,
            "is_vulnerable": bool(auc > 0.60 or acc > 0.60),
            "evaluation_samples": len(idx_test)
        }

    def evaluate_threshold_mia(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        target_col: str = "cvd_risk"
    ) -> Dict[str, Any]:
        """
        Threshold-based MIA: predicts membership if min distance to synthetic record <= tau.
        """
        X_train, X_test, X_syn, _ = self._normalize_features(train_df, test_df, syn_df, target_col)
        min_d_train = np.min(cdist(X_train, X_syn, metric="euclidean"), axis=1)
        min_d_test = np.min(cdist(X_test, X_syn, metric="euclidean"), axis=1)

        # Threshold tau set to median of combined distribution
        all_dists = np.concatenate([min_d_train, min_d_test])
        tau = float(np.median(all_dists))

        # Attacker decision rule: dist < tau -> member (1)
        preds_train = (min_d_train < tau).astype(int)
        preds_test = (min_d_test < tau).astype(int)

        y_true = np.concatenate([np.ones(len(min_d_train)), np.zeros(len(min_d_test))])
        y_pred = np.concatenate([preds_train, preds_test])

        # Scores inverted for AUC (smaller distance = higher probability of membership)
        scores = -all_dists
        auc = float(roc_auc_score(y_true, scores))
        acc = float(accuracy_score(y_true, y_pred))

        return {
            "threat_model": asdict(THREAT_MODELS["threshold_mia"]),
            "optimal_threshold_tau": round(tau, 4),
            "attack_accuracy": round(acc, 4),
            "attack_roc_auc": round(auc, 4),
            "baseline_accuracy": 0.5000,
            "is_vulnerable": bool(auc > 0.60)
        }

    def evaluate_dcr_nndr(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        target_col: str = "cvd_risk"
    ) -> Dict[str, Any]:
        """
        Computes Distance to Closest Record (DCR) and Nearest Neighbor Distance Ratio (NNDR).
        """
        X_train, X_test, X_syn, _ = self._normalize_features(train_df, test_df, syn_df, target_col)

        dists_train = cdist(X_syn, X_train, metric="euclidean")
        dists_test = cdist(X_syn, X_test, metric="euclidean")

        min_train = np.min(dists_train, axis=1)
        min_test = np.min(dists_test, axis=1)

        # Sorted distances for NNDR (distance to 1st nearest / distance to 2nd nearest)
        sorted_train = np.sort(dists_train, axis=1)
        nndr_train = sorted_train[:, 0] / np.maximum(1e-6, sorted_train[:, 1])

        # Exact and near-duplicate counts (Euclidean dist < 1e-3)
        exact_duplicates = int(np.sum(min_train < 1e-3))
        near_duplicates_p1 = int(np.sum(min_train < np.percentile(min_test, 1)))

        return {
            "threat_model": asdict(THREAT_MODELS["dcr_nndr"]),
            "median_dcr_to_train": round(float(np.median(min_train)), 4),
            "median_dcr_to_test": round(float(np.median(min_test)), 4),
            "p5_dcr_to_train": round(float(np.percentile(min_train, 5)), 4),
            "p5_dcr_to_test": round(float(np.percentile(min_test, 5)), 4),
            "p1_dcr_to_train": round(float(np.percentile(min_train, 1)), 4),
            "p1_dcr_to_test": round(float(np.percentile(min_test, 1)), 4),
            "mean_nndr": round(float(np.mean(nndr_train)), 4),
            "memorization_bias_ratio": round(float(np.mean(min_train < min_test)), 4),
            "exact_duplicate_count": exact_duplicates,
            "near_duplicate_count": near_duplicates_p1
        }

    def evaluate_attribute_inference(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        sensitive_col: str = "cvd_risk"
    ) -> Dict[str, Any]:
        """
        Attribute Inference Attack:
        Adversary trains a model purely on synthetic data D_syn to infer sensitive_col
        on real patient quasi-identifiers.
        """
        if sensitive_col not in train_df.columns:
            raise ValueError(f"Column '{sensitive_col}' not found in dataset.")

        feature_cols = [c for c in train_df.columns if c != sensitive_col]

        scaler = StandardScaler()
        X_syn = scaler.fit_transform(syn_df[feature_cols].values)
        y_syn = syn_df[sensitive_col].values.astype(int)

        X_real_test = scaler.transform(test_df[feature_cols].values)
        y_real_test = test_df[sensitive_col].values.astype(int)

        clf = GradientBoostingClassifier(random_state=self.random_state)
        clf.fit(X_syn, y_syn)

        probs = clf.predict_proba(X_real_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = float(accuracy_score(y_real_test, preds))
        auc = float(roc_auc_score(y_real_test, probs)) if len(np.unique(y_real_test)) > 1 else 0.5
        majority_prior = float(max(np.mean(y_real_test), 1.0 - np.mean(y_real_test)))

        return {
            "threat_model": asdict(THREAT_MODELS["attribute_inference"]),
            "sensitive_attribute": sensitive_col,
            "reconstruction_accuracy": round(acc, 4),
            "reconstruction_auc": round(auc, 4),
            "majority_class_baseline": round(majority_prior, 4),
            "reconstruction_advantage": round(max(0.0, acc - majority_prior), 4)
        }

    def evaluate_canary_leakage(
        self,
        base_train_df: pd.DataFrame,
        generator_factory,
        canary_multiplier: float = 3.5,
        n_syn_samples: int = 1000
    ) -> Dict[str, Any]:
        """
        Canary Experiment: Injects extreme outlier patient records into training data,
        trains the generator, and measures whether the exact canary or its near-neighborhood leaks.
        """
        # Create an outlier canary (e.g. extreme BP and age combination)
        canary_record = base_train_df.median(numeric_only=True).to_dict()
        canary_record["age"] = 94.0
        canary_record["systolic_bp"] = 215.0
        canary_record["blood_glucose"] = 310.0
        canary_record["hba1c"] = 14.0
        canary_record["cvd_risk"] = 1

        canary_df = pd.DataFrame([canary_record])
        train_with_canary = pd.concat([base_train_df, canary_df], ignore_index=True)

        # Train candidate generator with canary
        gen = generator_factory()
        gen.fit(train_with_canary)
        syn_df = gen.sample(n_samples=n_syn_samples, random_state=self.random_state)

        # Evaluate distance from synthetic samples to the injected canary
        cols = [c for c in base_train_df.columns if c != "cvd_risk"]
        scaler = StandardScaler()
        scaler.fit(base_train_df[cols].values)

        syn_scaled = scaler.transform(syn_df[cols].values)
        canary_scaled = scaler.transform(canary_df[cols].values)

        dists_to_canary = cdist(syn_scaled, canary_scaled, metric="euclidean").squeeze()
        min_dist_to_canary = float(np.min(dists_to_canary))
        median_dist_to_canary = float(np.median(dists_to_canary))

        # Check if any synthetic sample is within epsilon-ball of the canary
        leaked_count = int(np.sum(dists_to_canary < 0.25))

        return {
            "threat_model": asdict(THREAT_MODELS["canary_leakage"]),
            "canary_inserted": canary_record,
            "min_distance_to_canary": round(min_dist_to_canary, 4),
            "median_distance_to_canary": round(median_dist_to_canary, 4),
            "leaked_canary_copies": leaked_count,
            "canary_isolated": bool(leaked_count == 0)
        }

    def run_full_attack_suite(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        syn_df: pd.DataFrame,
        target_col: str = "cvd_risk"
    ) -> Dict[str, Any]:
        """Runs the entire battery of empirical privacy attacks."""
        logger.info("Running Empirical Privacy Attack Lab...")
        shadow_res = self.evaluate_shadow_mia(train_df, test_df, syn_df, target_col)
        threshold_res = self.evaluate_threshold_mia(train_df, test_df, syn_df, target_col)
        dcr_res = self.evaluate_dcr_nndr(train_df, test_df, syn_df, target_col)
        attr_res = self.evaluate_attribute_inference(train_df, test_df, syn_df, target_col)

        return {
            "shadow_mia": shadow_res,
            "threshold_mia": threshold_res,
            "dcr_nndr": dcr_res,
            "attribute_inference": attr_res,
            "overall_empirical_risk": "LOW" if shadow_res["attack_roc_auc"] <= 0.55 else "MODERATE" if shadow_res["attack_roc_auc"] <= 0.65 else "HIGH"
        }

