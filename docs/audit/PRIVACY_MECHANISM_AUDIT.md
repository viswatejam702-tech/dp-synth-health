# SYNTHESIZER-AI — Privacy Mechanism Audit (Phase 0)

- **Analytical Gaussian Mechanism (`generators/privacy_engine.py`):** Implements exact Balle & Wang (ICML 2018) CDF formula using stdlib `math.erfc` (`scipy` decoupled for serverless bundle size).
- **Adjacency Relations:** Explicitly models `ADD_REMOVE` (unbounded) vs `REPLACE` (bounded) via `AdjacencyRelation`.
- **Moments / RDP Accountant (`generators/privacy_accountant.py`):** Computes subsampled Gaussian RDP across `orders`, converts to $(\epsilon, \delta)$-DP, and binary-searches `calibrate_noise_multiplier()`.
- **Important Mathematical Caveats:**
  1. Never treat `epsilon` as a "percentage of privacy".
  2. Record-level DP does **not** automatically imply user-level DP unless contributions per user are strictly bounded.
  3. Data-dependent preprocessing (scalers, category discovery, hyperparameter tuning) must be explicitly marked as covered or **excluded** from an end-to-end DP claim.
  4. Non-private CTGAN / Gaussian Copula outputs must **never** be labeled differentially private.
- **Preservation:** Existing `privacy_engine.py` and `privacy_accountant.py` math is untouched.
