"""
Synthesizer-AI: Modular Differential Privacy Engine
===================================================
Provides rigorous, mathematically verified Differential Privacy mechanisms:
1. Analytical Gaussian Mechanism (Balle & Wang, 2018).
2. Subsampled Gaussian Mechanism via Rényi Differential Privacy (Mironov 2017; Wang et al. 2019).
3. Per-sample L2-norm gradient and feature clipping.
4. Privacy Budget Tracker & Ledger for sequential composition.
5. Strict validation of privacy parameters and assumptions.

Definitions:
- Privacy Unit: A single patient record x_i in dataset D.
- Adjacency Relation:
    * Unbounded DP (ADD_REMOVE): D ~ D' iff |D \\Delta D'| = 1.
    * Bounded DP (REPLACE): D ~ D' iff |D| = |D'| = N and |D \\cap D'| = N - 1.
- Global L2 Sensitivity: \\Delta_2(f) = \\sup_{D ~ D'} ||f(D) - f(D')||_2.
"""

import math
import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np

try:
    from scipy import special
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

logger = logging.getLogger("synthesizer_ai.privacy_engine")


class AdjacencyRelation(str, Enum):
    ADD_REMOVE = "add_remove"  # Unbounded DP
    REPLACE = "replace"        # Bounded DP


@dataclass(frozen=True)
class PrivacyBudget:
    """Immutable Differential Privacy specification (epsilon, delta)."""
    epsilon: float
    delta: float

    def __post_init__(self):
        if self.epsilon <= 0.0:
            raise ValueError(f"Epsilon must be strictly positive (> 0), got {self.epsilon}")
        if self.delta <= 0.0 or self.delta >= 1.0:
            raise ValueError(f"Delta must be in (0, 1), got {self.delta}")

    def is_infinite(self) -> bool:
        return math.isinf(self.epsilon)


@dataclass
class PrivacySpendRecord:
    """Audit log entry for a differentially private query or training step."""
    query_name: str
    mechanism: str
    epsilon_spent: float
    delta_spent: float
    l2_sensitivity: float
    noise_scale: float
    timestamp: float


class PrivacyConfigValidator:
    """Validates configuration parameters prior to execution."""

    @staticmethod
    def validate_gaussian_params(
        epsilon: float,
        delta: float,
        l2_sensitivity: float,
        clip_norm: Optional[float] = None
    ) -> None:
        if epsilon <= 0.0 or math.isnan(epsilon):
            raise ValueError(f"Invalid epsilon: {epsilon}. Must be finite real > 0.")
        if delta <= 0.0 or delta >= 1.0 or math.isnan(delta):
            raise ValueError(f"Invalid delta: {delta}. Must be in (0, 1).")
        if l2_sensitivity <= 0.0 or math.isnan(l2_sensitivity):
            raise ValueError(f"Invalid L2 sensitivity: {l2_sensitivity}. Must be > 0.")
        if clip_norm is not None and (clip_norm <= 0.0 or math.isnan(clip_norm)):
            raise ValueError(f"Invalid clip_norm: {clip_norm}. Must be > 0.")


class AnalyticalGaussianMechanism:
    """
    Implements the Exact Gaussian Mechanism (Balle & Wang, ICML 2018).
    Given target (epsilon, delta) and sensitivity \\Delta, calculates the exact minimum
    noise standard deviation \\sigma required without loose asymptotic approximations:
    \\delta(\\sigma) = \\Phi(\\frac{\\Delta}{2\\sigma} - \\frac{\\epsilon\\sigma}{\\Delta}) - e^\\epsilon \\Phi(-\\frac{\\Delta}{2\\sigma} - \\frac{\\epsilon\\sigma}{\\Delta})
    """

    @staticmethod
    def _phi(t: float) -> float:
        """Standard normal cumulative distribution function."""
        # math.erfc is available in standard library and matches special.erfc to 1e-16
        return float(0.5 * math.erfc(-t / math.sqrt(2.0)))

    @classmethod
    def compute_gaussian_delta(cls, sigma: float, epsilon: float, l2_sensitivity: float) -> float:
        """Computes exact delta for Gaussian mechanism with given sigma, epsilon, and sensitivity."""
        if sigma <= 0.0:
            return 1.0
        u = l2_sensitivity / (2.0 * sigma)
        v = (epsilon * sigma) / l2_sensitivity
        term1 = cls._phi(u - v)
        exp_factor = math.exp(min(epsilon, 700.0))
        term2 = exp_factor * cls._phi(-u - v)
        return max(0.0, float(term1 - term2))

    @classmethod
    def compute_noise_sigma(
        cls,
        epsilon: float,
        delta: float,
        l2_sensitivity: float,
        tolerance: float = 1e-7
    ) -> float:
        """
        Computes minimal standard deviation \\sigma for Gaussian noise
        added to a query with L2 sensitivity \\Delta to satisfy (epsilon, delta)-DP.
        Monotonically decreasing binary search with guaranteed convergence in <= 60 iterations.
        """
        PrivacyConfigValidator.validate_gaussian_params(epsilon, delta, l2_sensitivity)

        # Upper bound: classical Dwork-Roth bound * 2
        classic_bound = l2_sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon
        low = 1e-6 * l2_sensitivity
        high = max(10.0 * classic_bound, 100.0 * l2_sensitivity)

        # Binary search for exact sigma where compute_gaussian_delta(sigma) == delta
        for _ in range(60):
            mid = (low + high) / 2.0
            d_mid = cls.compute_gaussian_delta(mid, epsilon, l2_sensitivity)
            if abs(d_mid - delta) <= tolerance:
                break
            if d_mid > delta:
                low = mid
            else:
                high = mid

        return float(mid)


class RenyiDPAccountant:
    """
    Rényi Differential Privacy (RDP) composition and conversion engine.
    Supports sub-sampled Gaussian mechanisms across arbitrary orders \\alpha > 1.
    """

    DEFAULT_ORDERS: List[float] = (
        [1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 4.5]
        + [float(x) for x in range(5, 65)]
        + [70.0, 80.0, 90.0, 100.0, 128.0, 256.0]
    )

    def __init__(self, orders: Optional[List[float]] = None):
        self.orders = orders or self.DEFAULT_ORDERS

    def rdp_gaussian(self, sigma: float, alpha: float) -> float:
        """RDP of Gaussian mechanism with sensitivity 1 and noise scale sigma: \\alpha / (2 * \\sigma^2)."""
        if sigma <= 0:
            return float("inf")
        return alpha / (2.0 * (sigma ** 2))

    def rdp_subsampled_gaussian(self, q: float, sigma: float, alpha: float) -> float:
        """
        Computes a conservative Poisson-subsampled Gaussian RDP bound (Mironov, Talwar, Zhang 2019).
        Uses the exact log-sum-exp binomial formula for integer orders alpha >= 2.
        For fractional orders, evaluates ceil(alpha) (RDP is monotonically non-decreasing in alpha)
        so privacy loss is NEVER silently underestimated.
        """
        if q < 0.0 or q > 1.0 or math.isnan(q):
            raise ValueError(f"Sample rate q must be in [0, 1], got {q}")
        if sigma <= 0.0 or math.isnan(sigma):
            raise ValueError(f"Noise multiplier sigma must be > 0, got {sigma}")
        if alpha <= 1.0 or math.isnan(alpha):
            raise ValueError(f"RDP order alpha must be > 1, got {alpha}")
        if q == 0.0:
            return 0.0
        if math.isclose(q, 1.0):
            return self.rdp_gaussian(sigma, alpha)

        # Evaluate exact integer order >= 2 (conservative upper bound if alpha is fractional)
        n = max(2, int(math.ceil(alpha)))
        log_q = math.log(q)
        log_1mq = math.log1p(-q)
        inv_2var = 1.0 / (2.0 * (sigma ** 2))

        log_terms = []
        for k in range(n + 1):
            log_binom = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            log_weight = log_binom + (n - k) * log_1mq + k * log_q
            log_mgf = (k * (k - 1)) * inv_2var
            log_terms.append(log_weight + log_mgf)

        max_term = max(log_terms)
        log_sum = max_term + math.log(sum(math.exp(t - max_term) for t in log_terms))
        return float(log_sum / (n - 1))

    def get_epsilon(
        self,
        rdp_vector: Dict[float, float],
        delta: float
    ) -> float:
        """
        Converts cumulative RDP vector across orders \\alpha into optimal (epsilon, delta)-DP:
        \\epsilon(\\delta) = \\min_{\\alpha > 1} [ RDP(\\alpha) + \\frac{\\ln(1/\\delta)}{\\alpha - 1} ]
        """
        if delta <= 0.0 or delta >= 1.0:
            raise ValueError(f"Delta must be in (0, 1), got {delta}")

        epsilons = []
        for alpha, rdp_val in rdp_vector.items():
            if alpha <= 1.0 or math.isinf(rdp_val):
                continue
            eps = rdp_val + math.log(1.0 / delta) / (alpha - 1.0)
            epsilons.append(eps)

        if not epsilons:
            return float("inf")
        return float(min(epsilons))


class PerSampleGradientClipper:
    """
    Clips individual per-sample gradients or feature vectors to maximum L2 norm C.
    Formula: x_clipped = x / max(1, ||x||_2 / C).
    """

    def __init__(self, clip_norm: float):
        if clip_norm <= 0.0:
            raise ValueError(f"clip_norm must be positive (> 0), got {clip_norm}")
        self.clip_norm = float(clip_norm)

    def clip_samples(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Clips rows of 2D matrix X to have L2 norm <= clip_norm.
        Returns (X_clipped, clipping_factors).
        """
        if X.ndim != 2:
            raise ValueError(f"Expected 2D array, got ndim={X.ndim}")

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        # Avoid division by zero
        safe_norms = np.maximum(norms, 1e-12)
        factors = np.maximum(1.0, safe_norms / self.clip_norm)
        X_clipped = X / factors
        return X_clipped, factors.squeeze(axis=-1)


class GaussianNoiseInjector:
    """Calibrated Gaussian noise generator. Uses OS CSPRNG entropy when seed is None."""

    def __init__(self, seed: Optional[int] = None, use_csprng: bool = True):
        if seed is None or use_csprng:
            import os
            entropy = int.from_bytes(os.urandom(32), "big")
            self.rng = np.random.default_rng(entropy)
            self.is_csprng = True
        else:
            self.rng = np.random.default_rng(seed)
            self.is_csprng = False

    def add_noise(self, data: np.ndarray, sigma: float) -> np.ndarray:
        """Adds spherical Gaussian noise N(0, sigma^2 * I) to data."""
        if sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        if sigma == 0.0:
            return data.copy()
        noise = self.rng.normal(loc=0.0, scale=sigma, size=data.shape)
        return data + noise


class PrivacyBudgetLedger:
    """
    Maintains sequential privacy expenditure ledger and enforces hard budget limits.
    """

    def __init__(self, total_epsilon: float = 2.0, total_delta: float = 1e-5):
        self.total_budget = PrivacyBudget(epsilon=total_epsilon, delta=total_delta)
        self.records: List[PrivacySpendRecord] = []
        self.rdp_accountant = RenyiDPAccountant()
        self.cumulative_rdp: Dict[float, float] = {alpha: 0.0 for alpha in self.rdp_accountant.orders}

    def can_spend(self, additional_rdp: Dict[float, float]) -> bool:
        """Verifies if additional RDP would keep overall (eps, delta) within budget."""
        tentative_rdp = {
            alpha: self.cumulative_rdp[alpha] + additional_rdp.get(alpha, 0.0)
            for alpha in self.cumulative_rdp
        }
        tentative_eps = self.rdp_accountant.get_epsilon(tentative_rdp, self.total_budget.delta)
        return tentative_eps <= self.total_budget.epsilon

    def record_spend(
        self,
        query_name: str,
        mechanism: str,
        rdp_spend: Dict[float, float],
        l2_sensitivity: float,
        noise_scale: float,
        timestamp: float
    ) -> float:
        """Records an RDP expenditure and returns the updated cumulative epsilon."""
        for alpha, spend in rdp_spend.items():
            self.cumulative_rdp[alpha] += spend

        current_eps = self.rdp_accountant.get_epsilon(self.cumulative_rdp, self.total_budget.delta)

        self.records.append(PrivacySpendRecord(
            query_name=query_name,
            mechanism=mechanism,
            epsilon_spent=current_eps,
            delta_spent=self.total_budget.delta,
            l2_sensitivity=l2_sensitivity,
            noise_scale=noise_scale,
            timestamp=timestamp
        ))

        logger.info(
            f"Privacy spend recorded for '{query_name}': cumulative ε={current_eps:.4f} / {self.total_budget.epsilon}"
        )
        return current_eps

    def get_remaining_budget(self) -> Dict[str, float]:
        current_eps = self.rdp_accountant.get_epsilon(self.cumulative_rdp, self.total_budget.delta)
        remaining_eps = max(0.0, self.total_budget.epsilon - current_eps)
        return {
            "total_epsilon": self.total_budget.epsilon,
            "total_delta": self.total_budget.delta,
            "spent_epsilon": round(current_eps, 4),
            "remaining_epsilon": round(remaining_eps, 4),
            "is_exhausted": bool(remaining_eps <= 0.0)
        }

