"""
Gaussian Copula Tabular Synthesizer
===================================
Models marginal distributions and joint dependencies via parametric Copulas.
"""

import math
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from generators.base_generator import BaseSynthesizer

try:
    from scipy import stats
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    if _HAVE_SCIPY:
        return stats.norm.cdf(z)
    erf_vec = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf_vec(z / np.sqrt(2.0)))


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    if _HAVE_SCIPY:
        return stats.norm.ppf(p)

    def _single_ppf(val: float) -> float:
        a = [-3.969683028665376e+01, 2.204091107936975e+02, -2.755569476082260e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        p_low = 0.02425
        p_high = 1.0 - p_low
        if val <= 0.0: return -8.0
        if val >= 1.0: return 8.0
        if val < p_low:
            q = math.sqrt(-2.0 * math.log(val))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        if val <= p_high:
            q = val - 0.5
            r = q * q
            return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
        q = math.sqrt(-2.0 * math.log(1.0 - val))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)

    return np.vectorize(_single_ppf)(p)


class GaussianCopulaSynthesizer(BaseSynthesizer):
    def __init__(self, random_state: int = 42):
        super().__init__(name="Gaussian Copula (Parametric Baseline)", epsilon=float("inf"), delta=0.0)
        self.random_state = random_state
        self.marginals = {}
        self.corr_matrix = None

    def fit(self, df: pd.DataFrame, categorical_cols: list = None) -> "GaussianCopulaSynthesizer":
        np.random.seed(self.random_state)
        self.feature_columns = list(df.columns)
        cat_cols = categorical_cols or ["gender", "smoking_status", "cvd_risk"]

        transformed_cols = []
        for col in self.feature_columns:
            data = df[col].values
            if col in cat_cols:
                # Empirical discrete CDF
                vals, counts = np.unique(data, return_counts=True)
                probs = counts / len(data)
                cum_probs = np.cumsum(probs)
                self.marginals[col] = {"type": "discrete", "vals": vals, "cum_probs": cum_probs}
                
                # Transform to Uniform (0, 1) and standard normal
                u = np.array([cum_probs[np.where(vals == v)[0][0]] - (probs[np.where(vals == v)[0][0]] / 2.0) for v in data])
                z = _norm_ppf(np.clip(u, 1e-4, 1 - 1e-4))
            else:
                # Continuous normal distribution fitting
                mean, std = np.mean(data), max(1e-4, np.std(data))
                self.marginals[col] = {"type": "continuous", "mean": mean, "std": std}
                z = (data - mean) / std

            transformed_cols.append(z.reshape(-1, 1))

        Z = np.hstack(transformed_cols)
        self.corr_matrix = np.corrcoef(Z, rowvar=False) + 1e-5 * np.eye(len(self.feature_columns))
        self.is_fitted = True
        return self

    def sample(self, n_samples: int, random_state: int = 42) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Synthesizer must be fitted before sampling.")

        np.random.seed(random_state)
        Z_syn = np.random.multivariate_normal(
            mean=np.zeros(len(self.feature_columns)),
            cov=self.corr_matrix,
            size=n_samples
        )

        out_cols = {}
        for idx, col in enumerate(self.feature_columns):
            z = Z_syn[:, idx]
            info = self.marginals[col]
            if info["type"] == "discrete":
                u = _norm_cdf(z)
                vals = info["vals"]
                cum_probs = info["cum_probs"]
                cat_sampled = np.searchsorted(cum_probs, u)
                cat_sampled = np.clip(cat_sampled, 0, len(vals) - 1)
                out_cols[col] = vals[cat_sampled]
            else:
                recovered = (z * info["std"]) + info["mean"]
                out_cols[col] = np.round(recovered, 2)

        df_syn = pd.DataFrame(out_cols)
        return df_syn[self.feature_columns]
