"""
Statistical Fidelity and Distributional Distance Metrics
=========================================================
Computes statistical similarity between Real and Synthetic patient populations:
1. Wasserstein Distance (Earth Mover's Distance)
2. Jensen-Shannon Divergence (JSD)
3. Correlation Matrix Frobenius Norm Difference
4. Kolmogorov-Smirnov (KS) 2-Sample Test
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

try:
    from scipy.stats import wasserstein_distance as _sp_wasserstein, ks_2samp as _sp_ks
    from scipy.spatial.distance import jensenshannon as _sp_jsd
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


def _calc_wasserstein(u_values: np.ndarray, v_values: np.ndarray) -> float:
    if _HAVE_SCIPY:
        return float(_sp_wasserstein(u_values, v_values))
    u = np.sort(u_values)
    v = np.sort(v_values)
    all_vals = np.concatenate([u, v])
    all_vals.sort()
    u_cdf = np.searchsorted(u, all_vals, side='right') / len(u)
    v_cdf = np.searchsorted(v, all_vals, side='right') / len(v)
    deltas = np.diff(all_vals)
    return float(np.sum(np.multiply(np.abs(u_cdf[:-1] - v_cdf[:-1]), deltas)))


def _calc_ks_stat(data1: np.ndarray, data2: np.ndarray) -> Tuple[float, float]:
    if _HAVE_SCIPY:
        res = _sp_ks(data1, data2)
        return float(res.statistic), float(res.pvalue)
    n1, n2 = len(data1), len(data2)
    d1 = np.sort(data1)
    d2 = np.sort(data2)
    all_d = np.concatenate([d1, d2])
    all_d.sort()
    cdf1 = np.searchsorted(d1, all_d, side='right') / n1
    cdf2 = np.searchsorted(d2, all_d, side='right') / n2
    stat = float(np.max(np.abs(cdf1 - cdf2)))
    # Asymptotic p-value approximation for Kolmogorov-Smirnov
    en = np.sqrt(n1 * n2 / (n1 + n2))
    p_val = max(0.0, min(1.0, 2.0 * np.exp(-2.0 * ((stat * en) ** 2))))
    return stat, float(p_val)


def _calc_jensenshannon(p: np.ndarray, q: np.ndarray) -> float:
    if _HAVE_SCIPY:
        return float(_sp_jsd(p, q))
    m = 0.5 * (p + q)
    kl_p = np.sum(np.where(p > 0, p * np.log(p / m), 0.0))
    kl_q = np.sum(np.where(q > 0, q * np.log(q / m), 0.0))
    return float(np.sqrt(max(0.0, 0.5 * kl_p + 0.5 * kl_q)))


class FidelityEvaluator:
    """
    Computes statistical similarity and distributional drift between real and synthetic data.
    """
    def __init__(self, continuous_cols: List[str] = None):
        self.continuous_cols = continuous_cols or [
            "age", "bmi", "systolic_bp", "diastolic_bp", "heart_rate",
            "blood_glucose", "hba1c", "cholesterol_total", "ldl", "hdl", "creatinine"
        ]

    def evaluate_fidelity(self, real_df: pd.DataFrame, syn_df: pd.DataFrame) -> Dict[str, Any]:
        wasserstein_scores = {}
        ks_stats = {}
        jsd_scores = {}

        for col in self.continuous_cols:
            if col in real_df.columns and col in syn_df.columns:
                r_vals = real_df[col].dropna().values
                s_vals = syn_df[col].dropna().values
                
                # 1. Wasserstein Distance (normalized by real std)
                std_r = max(1e-4, np.std(r_vals))
                w_dist = _calc_wasserstein(r_vals, s_vals) / std_r
                wasserstein_scores[col] = round(float(w_dist), 4)

                # 2. Kolmogorov-Smirnov 2-Sample Test
                ks_stat, ks_pval = _calc_ks_stat(r_vals, s_vals)
                ks_stats[col] = {
                    "statistic": round(float(ks_stat), 4),
                    "p_value": round(float(ks_pval), 4)
                }

                # 3. Jensen-Shannon Divergence on 30-bin histograms
                r_hist, bin_edges = np.histogram(r_vals, bins=30, density=True)
                s_hist, _ = np.histogram(s_vals, bins=bin_edges, density=True)
                # Add small epsilon for stability
                r_hist = (r_hist + 1e-6) / np.sum(r_hist + 1e-6)
                s_hist = (s_hist + 1e-6) / np.sum(s_hist + 1e-6)
                js_div = _calc_jensenshannon(r_hist, s_hist)
                jsd_scores[col] = round(float(js_div), 4)

        # 4. Correlation Matrix Frobenius Norm Difference
        common_cols = [c for c in self.continuous_cols if c in real_df.columns and c in syn_df.columns]
        corr_real = real_df[common_cols].corr().values
        corr_syn = syn_df[common_cols].corr().values
        frob_diff = np.linalg.norm(corr_real - corr_syn, ord='fro')
        norm_frob_diff = frob_diff / np.linalg.norm(corr_real, ord='fro')

        mean_w_dist = round(float(np.mean(list(wasserstein_scores.values()))), 4)
        mean_jsd = round(float(np.mean(list(jsd_scores.values()))), 4)

        return {
            "mean_normalized_wasserstein_distance": mean_w_dist,
            "mean_jensen_shannon_divergence": mean_jsd,
            "correlation_matrix_frobenius_drift": round(float(norm_frob_diff), 4),
            "feature_wasserstein_distances": wasserstein_scores,
            "feature_jsd_divergences": jsd_scores,
            "ks_test_results": ks_stats,
            "overall_fidelity_score_pct": round(max(0.0, (1.0 - (mean_w_dist * 0.4 + mean_jsd * 0.4 + norm_frob_diff * 0.2)) * 100.0), 2)
        }
