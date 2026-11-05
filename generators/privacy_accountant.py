"""
Rényi Differential Privacy (RDP) & Moments Privacy Accountant
============================================================
Tracks and converts Rényi DP to standard (epsilon, delta)-DP bounds.
Based on Mironov (2017), Abadi et al. (2016), and Balle & Wang (2018).
"""

import math
from typing import List, Tuple, Dict, Any, Optional
from generators.privacy_engine import (
    RenyiDPAccountant,
    AnalyticalGaussianMechanism,
    PrivacyConfigValidator,
    PrivacyBudget
)


class MomentsAccountant:
    """
    Computes exact (epsilon, delta) differential privacy parameters
    for Subsampled Gaussian Mechanisms and Analytical Gaussian mechanisms.
    """
    def __init__(self, target_delta: float = 1e-5):
        if target_delta <= 0.0 or target_delta >= 1.0:
            raise ValueError(f"target_delta must be in (0, 1), got {target_delta}")
        self.target_delta = target_delta
        self.rdp_engine = RenyiDPAccountant()
        self.orders = self.rdp_engine.orders

    def compute_rdp_step(self, q: float, noise_multiplier: float, alpha: float) -> float:
        """
        Computes RDP of Gaussian mechanism with subsampling ratio q.
        """
        return self.rdp_engine.rdp_subsampled_gaussian(q=q, sigma=noise_multiplier, alpha=alpha)

    def get_epsilon(self, steps: int, noise_multiplier: float, sample_rate: float) -> float:
        """
        Calculates optimal epsilon given total steps, noise multiplier sigma, and batch subsampling rate q.
        """
        if noise_multiplier <= 0:
            return float("inf")

        rdp_vector = {}
        for alpha in self.orders:
            step_rdp = self.compute_rdp_step(q=sample_rate, noise_multiplier=noise_multiplier, alpha=alpha)
            rdp_vector[alpha] = steps * step_rdp

        return self.rdp_engine.get_epsilon(rdp_vector=rdp_vector, delta=self.target_delta)

    def calibrate_noise_multiplier(
        self,
        target_epsilon: float,
        steps: int,
        sample_rate: float,
        tolerance: float = 0.01
    ) -> float:
        """
        Binary searches for the required noise multiplier sigma to hit target_epsilon.
        """
        if target_epsilon == float("inf"):
            return 0.0

        PrivacyConfigValidator.validate_gaussian_params(
            epsilon=target_epsilon,
            delta=self.target_delta,
            l2_sensitivity=1.0
        )

        low, high = 0.01, 50.0
        for _ in range(60):
            mid = (low + high) / 2.0
            eps = self.get_epsilon(steps=steps, noise_multiplier=mid, sample_rate=sample_rate)
            if abs(eps - target_epsilon) < tolerance:
                return round(mid, 4)
            if eps > target_epsilon:
                low = mid
            else:
                high = mid

        return round(mid, 4)

    def calibrate_single_query_sigma(
        self,
        target_epsilon: float,
        l2_sensitivity: float
    ) -> float:
        """
        Uses the Analytical Gaussian Mechanism (Balle & Wang 2018) for single-query sensitivity.
        """
        return AnalyticalGaussianMechanism.compute_noise_sigma(
            epsilon=target_epsilon,
            delta=self.target_delta,
            l2_sensitivity=l2_sensitivity
        )
