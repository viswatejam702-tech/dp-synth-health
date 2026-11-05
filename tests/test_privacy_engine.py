"""
Comprehensive Test Suite for Synthesizer-AI Privacy Engine & Attack Lab
========================================================================
Validates mathematical differential privacy mechanics, gradient clipping,
RDP accounting, attack simulation, utility protocols, and experiment tracking.
"""

import math
import unittest
import numpy as np
import pandas as pd

from generators.privacy_engine import (
    AnalyticalGaussianMechanism,
    RenyiDPAccountant,
    PerSampleGradientClipper,
    PrivacyBudgetLedger,
    PrivacyConfigValidator,
    PrivacyBudget
)
from generators.dp_generator import DifferentiallyPrivateSynthesizer
from generators.preprocessing import RobustClinicalPreprocessor, ClinicalSchemaValidator
from validation.attack_lab import PrivacyAttackLab
from validation.utility_evaluator import ClinicalUtilityEvaluator, compute_bootstrap_ci, compute_expected_calibration_error
from experiments.experiment_manager import ExperimentManager, compute_dataframe_sha256, compute_model_artifact_hash


class TestPrivacyEngine(unittest.TestCase):
    """Mathematical verification of differential privacy algorithms."""

    def test_analytical_gaussian_mechanism_delta_match(self):
        """Verify that calibrated sigma yields exact target delta."""
        eps = 2.0
        target_delta = 1e-5
        sens = 1.0

        sigma = AnalyticalGaussianMechanism.compute_noise_sigma(
            epsilon=eps,
            delta=target_delta,
            l2_sensitivity=sens
        )
        self.assertGreater(sigma, 0.0)
        
        # Verify calibrated delta
        verified_delta = AnalyticalGaussianMechanism.compute_gaussian_delta(sigma, eps, sens)
        self.assertAlmostEqual(verified_delta, target_delta, places=5)

    def test_analytical_gaussian_mechanism_monotonicity(self):
        """Larger epsilon should require less noise standard deviation sigma."""
        delta = 1e-5
        sens = 1.0

        sigma_eps1 = AnalyticalGaussianMechanism.compute_noise_sigma(1.0, delta, sens)
        sigma_eps2 = AnalyticalGaussianMechanism.compute_noise_sigma(2.0, delta, sens)
        sigma_eps5 = AnalyticalGaussianMechanism.compute_noise_sigma(5.0, delta, sens)

        self.assertGreater(sigma_eps1, sigma_eps2)
        self.assertGreater(sigma_eps2, sigma_eps5)

    def test_privacy_config_validator_rejections(self):
        """Verify strict rejection of invalid or non-private parameter inputs."""
        # Non-positive epsilon
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=-1.0, delta=1e-5, l2_sensitivity=1.0)
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=0.0, delta=1e-5, l2_sensitivity=1.0)
        
        # Delta out of (0, 1) bounds
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=1.0, delta=0.0, l2_sensitivity=1.0)
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=1.0, delta=1.0, l2_sensitivity=1.0)
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=1.0, delta=-1e-4, l2_sensitivity=1.0)

        # Invalid clip norm
        with self.assertRaises(ValueError):
            PrivacyConfigValidator.validate_gaussian_params(epsilon=1.0, delta=1e-5, l2_sensitivity=1.0, clip_norm=0.0)

    def test_per_sample_gradient_clipper(self):
        """Verify strict L2 norm bounding behavior."""
        clipper = PerSampleGradientClipper(clip_norm=1.0)

        # Matrix with 3 rows: row 0 norm < 1, row 1 norm == 1, row 2 norm > 1
        X = np.array([
            [0.3, 0.4],     # norm = 0.5
            [0.6, 0.8],     # norm = 1.0
            [3.0, 4.0]      # norm = 5.0
        ])

        X_clipped, factors = clipper.clip_samples(X)

        # Row 0 should be unchanged
        np.testing.assert_allclose(X_clipped[0], [0.3, 0.4])
        self.assertEqual(factors[0], 1.0)

        # Row 1 should be unchanged
        np.testing.assert_allclose(X_clipped[1], [0.6, 0.8])
        self.assertEqual(factors[1], 1.0)

        # Row 2 should be scaled down to unit norm
        self.assertAlmostEqual(np.linalg.norm(X_clipped[2]), 1.0)
        self.assertAlmostEqual(factors[2], 5.0)

    def test_rdp_accountant_conversion(self):
        """Verify RDP computation and conversion to (epsilon, delta)-DP."""
        accountant = RenyiDPAccountant()
        sigma = 2.0
        q = 0.1
        steps = 100
        delta = 1e-5

        rdp_vector = {}
        for alpha in accountant.orders:
            rdp_step = accountant.rdp_subsampled_gaussian(q=q, sigma=sigma, alpha=alpha)
            rdp_vector[alpha] = steps * rdp_step

        eps = accountant.get_epsilon(rdp_vector=rdp_vector, delta=delta)
        self.assertGreater(eps, 0.0)
        self.assertFalse(math.isinf(eps))

    def test_privacy_budget_ledger(self):
        """Verify sequential budget consumption and exhaustion detection."""
        ledger = PrivacyBudgetLedger(total_epsilon=2.0, total_delta=1e-5)
        self.assertFalse(ledger.get_remaining_budget()["is_exhausted"])

        # Spend 1.0 epsilon
        dummy_rdp_small = {alpha: 0.01 for alpha in ledger.rdp_accountant.orders}
        eps_spent = ledger.record_spend("test_query_1", "Gaussian", dummy_rdp_small, 1.0, 2.0, 100.0)
        self.assertGreater(eps_spent, 0.0)
        self.assertLess(eps_spent, 2.0)

        # Large spend exceeding total
        dummy_rdp_huge = {alpha: 5.0 for alpha in ledger.rdp_accountant.orders}
        self.assertFalse(ledger.can_spend(dummy_rdp_huge))


class TestPreprocessingAndGenerators(unittest.TestCase):
    """Test clinical data preprocessing and generator modular contracts."""

    def setUp(self):
        np.random.seed(42)
        n = 100
        self.df = pd.DataFrame({
            "age": np.random.uniform(20, 80, size=n),
            "bmi": np.random.uniform(18, 40, size=n),
            "systolic_bp": np.random.uniform(90, 180, size=n),
            "blood_glucose": np.random.uniform(70, 200, size=n),
            "gender": np.random.choice([0, 1], size=n),
            "smoking_status": np.random.choice([0, 1, 2], size=n),
            "cvd_risk": np.random.choice([0, 1], size=n)
        })

    def test_robust_preprocessor_bounds(self):
        """Verify normalized representation falls strictly within [-1.0, 1.0]."""
        preproc = RobustClinicalPreprocessor()
        preproc.fit(self.df)
        X_norm = preproc.transform(self.df)

        self.assertGreaterEqual(float(np.min(X_norm)), -1.0)
        self.assertLessEqual(float(np.max(X_norm)), 1.0)

        # Inversion retains correct column names and schema
        recovered_df = preproc.inverse_transform(X_norm)
        self.assertEqual(len(recovered_df), len(self.df))
        self.assertIn("cvd_risk", recovered_df.columns)
        self.assertIn("age", recovered_df.columns)

    def test_dp_synthesizer_determinism(self):
        """Verify identical random seeds produce identical synthetic samples."""
        gen1 = DifferentiallyPrivateSynthesizer(epsilon=2.0, random_state=123)
        gen1.fit(self.df)
        syn1 = gen1.sample(50, random_state=42)

        gen2 = DifferentiallyPrivateSynthesizer(epsilon=2.0, random_state=123)
        gen2.fit(self.df)
        syn2 = gen2.sample(50, random_state=42)

        pd.testing.assert_frame_equal(syn1, syn2)

    def test_dp_audit_provenance_structure(self):
        """Verify audit provenance dictionary contains expected mathematical parameters."""
        gen = DifferentiallyPrivateSynthesizer(epsilon=2.0, delta=1e-5, clip_norm=1.5, random_state=42)
        gen.fit(self.df)
        summary = gen.get_privacy_audit_summary()

        self.assertTrue(summary["is_differentially_private"])
        self.assertEqual(summary["claimed_guarantee"], "(2.00, 1.0e-05)-DP")
        self.assertIn("sigma_mean", summary["provenance"])
        self.assertIn("sigma_cov", summary["provenance"])
        self.assertEqual(summary["provenance"]["clip_norm_C"], 1.5)


class TestAttackLabAndUtility(unittest.TestCase):
    """Test empirical attack lab and downstream utility validation."""

    def setUp(self):
        np.random.seed(42)
        n = 150
        self.train_df = pd.DataFrame({
            "age": np.random.uniform(30, 75, size=n),
            "bmi": np.random.uniform(20, 35, size=n),
            "systolic_bp": np.random.uniform(100, 160, size=n),
            "blood_glucose": np.random.uniform(80, 160, size=n),
            "gender": np.random.choice([0, 1], size=n),
            "cvd_risk": np.random.choice([0, 1], size=n)
        })
        self.test_df = pd.DataFrame({
            "age": np.random.uniform(30, 75, size=50),
            "bmi": np.random.uniform(20, 35, size=50),
            "systolic_bp": np.random.uniform(100, 160, size=50),
            "blood_glucose": np.random.uniform(80, 160, size=50),
            "gender": np.random.choice([0, 1], size=50),
            "cvd_risk": np.random.choice([0, 1], size=50)
        })

    def test_attack_lab_battery(self):
        """Verify that PrivacyAttackLab runs full battery of attacks without errors."""
        gen = DifferentiallyPrivateSynthesizer(epsilon=2.0, random_state=42)
        gen.fit(self.train_df)
        syn_df = gen.sample(100, random_state=42)

        lab = PrivacyAttackLab(random_state=42)
        results = lab.run_full_attack_suite(self.train_df, self.test_df, syn_df, target_col="cvd_risk")

        self.assertIn("shadow_mia", results)
        self.assertIn("threshold_mia", results)
        self.assertIn("dcr_nndr", results)
        self.assertIn("attribute_inference", results)
        self.assertIn("overall_empirical_risk", results)

        # DP generator should yield low membership advantage
        self.assertLessEqual(results["shadow_mia"]["attack_roc_auc"], 0.70)

    def test_utility_evaluator_metrics(self):
        """Verify TSTR vs TRTR utility metrics and bootstrap confidence intervals."""
        gen = DifferentiallyPrivateSynthesizer(epsilon=5.0, random_state=42)
        gen.fit(self.train_df)
        syn_df = gen.sample(100, random_state=42)

        evaluator = ClinicalUtilityEvaluator(random_state=42)
        clf_res = evaluator.evaluate_classification_tstr(
            self.train_df, self.test_df, syn_df, target_col="cvd_risk"
        )

        self.assertIn("trtr_baseline", clf_res)
        self.assertIn("tstr_synthetic", clf_res)
        self.assertIn("roc_auc_ci_95", clf_res["tstr_synthetic"])
        self.assertIn("ece", clf_res["tstr_synthetic"])

        # Continuous regression utility check
        reg_res = evaluator.evaluate_regression_tstr(
            self.train_df, self.test_df, syn_df, target_col="systolic_bp"
        )
        self.assertIn("r2_utility_gap", reg_res)

    def test_experiment_manager_provenance(self):
        """Verify experiment logging, cryptographic hashing, and JSON serialization."""
        gen = DifferentiallyPrivateSynthesizer(epsilon=2.0, random_state=42)
        gen.fit(self.train_df)

        exp_mgr = ExperimentManager()
        record = exp_mgr.log_experiment(
            experiment_id="TEST-EXP-001",
            train_df=self.train_df,
            model=gen,
            utility_results={"auc": 0.72},
            privacy_results={"mia_auc": 0.51},
            training_duration_sec=0.45
        )

        self.assertEqual(record.experiment_id, "TEST-EXP-001")
        self.assertTrue(len(record.dataset_sha256) == 64)
        self.assertTrue(len(record.model_artifact_hash) == 64)
        self.assertIn("numpy_version", record.hardware_telemetry)


if __name__ == "__main__":
    unittest.main()

