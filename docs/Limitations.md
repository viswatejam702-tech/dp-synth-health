# ⚠️ Synthesizer-AI: Scientific Assumptions & Known Limitations

## 1. Differential Privacy Assumptions

1. **Independent and Identically Distributed (IID) Records:**
   - Standard Differential Privacy assumes that individual records in dataset $D$ are independent. If records share correlation (e.g. repeated measurements of the same chronic patient across hospital visits, or family members sharing genetics), group differential privacy scaling applies:
     $$\epsilon_{\text{group}} = k \cdot \epsilon$$
     where $k$ is the maximum multiplicity of a patient's appearances.
2. **Global Sensitivity Bounding:**
   - The privacy guarantee relies on the assumption that clinical records fall within the pre-defined physiological bounds (`RobustClinicalPreprocessor`). Outliers outside these bounds are clamped to reference limits. If unclipped data were passed directly, the empirical sensitivity could exceed $C$, violating the $(\epsilon, \delta)$ guarantee.

---

## 2. Empirical Attack Lab Limitations

1. **Empirical Attacks are Lower Bounds:**
   - A Membership Inference Attack with an empirical AUC of $0.512$ indicates that the specific shadow model evaluated did not detect significant signal. It does not prove that an adversary with additional auxiliary side-information (e.g., knowledge of specific clinical trial dates or location) could not achieve a higher attack success rate.
2. **DCR Sensitivity to Dimension:**
   - In high-dimensional spaces ($D > 50$), the distance to closest record (DCR) suffers from the curse of dimensionality, where distance distributions concentrate. The DCR metrics must be interpreted alongside normalized Wasserstein distances and MIA AUC.

---

## 3. Downstream Clinical Utility Limitations

1. **Higher-Order Multi-Feature Interactions:**
   - The second-order multivariate Gaussian generator accurately preserves pairwise feature covariances and marginal distributions. However, higher-order non-linear interactions ($3+$ variable interaction manifolds) are regularized towards the mean under the Gaussian mechanism.
2. **Subgroup Performance Disparities:**
   - Under strong differential privacy ($\epsilon \le 0.5$), minority cohorts (e.g., rare diseases or extreme age groups) experience higher relative utility degradation than the majority population because the uniform spherical noise $\mathcal{N}(0, \sigma^2 I)$ has a higher relative signal-to-noise impact on sparse sub-populations.

