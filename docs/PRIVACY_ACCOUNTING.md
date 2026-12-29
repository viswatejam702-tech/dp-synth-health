# Privacy Accounting Methodology (`docs/PRIVACY_ACCOUNTING.md`)

> **Status Warning:** Until preprocessing uses strictly public/user-declared bounds and the end-to-end mechanism undergoes independent cryptographic & DP expert review, releases where `preprocessor.fit(df)` touches private data are labeled **`UNVERIFIED — NO FORMAL PRIVACY GUARANTEE`**.

## 1. Analytic Gaussian Mean & Covariance Synthesizer (`generators/dp_generator.py`)
- **Privacy Unit:** Single record $x_i \in D$.
- **Clipping:** Per-sample $L_2$ norm clipping $\|x_i\|_2 \le C$.
- **Released Statistics:**
  1. Clipped mean $\mu = \frac{1}{N}\sum x_i$, sensitivity $\Delta_2(\mu) = C / N$ (add/remove bounded $N$).
  2. Clipped covariance $\Sigma = \frac{1}{N}\sum (x_i - \mu)(x_i - \mu)^T$, sensitivity $\Delta_F(\Sigma) = 2C^2 / N$.
- **Budget Allocation:** Basic sequential composition: $(\epsilon/2, \delta/2)$ for $\mu$ and $(\epsilon/2, \delta/2)$ for $\Sigma$ using the exact Analytic Gaussian Mechanism (Balle & Wang, ICML 2018).
- **Randomness:** Seeded via `os.urandom(32)` CSPRNG by default (`use_csprng=True`).
- **Post-Processing:** Symmetric projection & PSD eigenvalue clipping ($\lambda_i \ge 10^{-4}$).

## 2. Poisson-Subsampled Gaussian RDP Accountant (`generators/privacy_engine.py`)
The legacy simplified bound $q^2 \alpha / (2\sigma^2)$ has been replaced with the exact integer-order binomial log-sum-exp formulation (Mironov, Talwar, Zhang 2019):
$$D_\alpha\big((1-q)\mathcal{N}(0,\sigma^2) + q\mathcal{N}(1,\sigma^2)\;\|\;\mathcal{N}(0,\sigma^2)\big) = \frac{1}{\alpha - 1}\ln \sum_{k=0}^{\alpha} \binom{\alpha}{k}(1-q)^{\alpha - k} q^k \exp\!\left(\frac{k(k-1)}{2\sigma^2}\right)$$
- For non-integer $\alpha > 1$, the accountant evaluates the conservative ceiling integer order $\lceil \alpha \rceil$ (since RDP is non-decreasing in $\alpha$), preventing silent underestimation.
- All invalid parameters (`q < 0`, `q > 1`, `sigma <= 0`, `alpha <= 1`, `delta not in (0, 1)`) raise `ValueError`.
- **Important:** This DP-SGD subsampled accountant is **NOT** applied to the Analytic Gaussian mean/covariance release — each mechanism uses its own exact analysis.

## 3. Covered vs. Uncovered Pipeline Stages
- **Covered:** Clipped mean query, clipped covariance query, Gaussian noise addition, PSD post-processing, downstream sampling.
- **Uncovered (marks run `UNVERIFIED`):** Data-dependent `preprocessor.fit(df)` scaling, repeated hyperparameter tuning, data-dependent column selection.
