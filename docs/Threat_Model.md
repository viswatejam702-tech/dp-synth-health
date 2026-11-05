# 🛡️ Synthesizer-AI: Adversarial Threat Model & Attack Formulations

## 1. Threat Environment & Adversary Assumptions

Differential privacy establishes mathematical bounds against an arbitrary adversary with unbounded auxiliary knowledge. However, empirical privacy auditing requires defining concrete threat vectors to measure empirical leakage.

| Attack Vector | Adversary Goal | Attacker Knowledge | Attack Mechanism | Baseline Metric | Vulnerability Threshold |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Shadow-Model MIA** | Infer whether target record $x \in D_{\text{train}}$ | Black-box query access to $D_{\text{syn}}$ | Trains Random Forest on distance statistics to $D_{\text{syn}}$ | 50.0% accuracy / 0.500 AUC | ROC-AUC $> 0.60$ |
| **Distance-Threshold MIA** | Classify members via proximity threshold $\tau$ | Target record $x$, synthetic cohort $D_{\text{syn}}$ | Evaluates $\min_{s \in D_{\text{syn}}} \|x - s\|_2 \le \tau$ | 50.0% accuracy | ROC-AUC $> 0.60$ |
| **DCR Proximity Disclosure** | Detect near-identical copies or data regurgitation | Real records $D_{\text{train}}, D_{\text{test}}$, synthetic $D_{\text{syn}}$ | Computes 1st and 5th percentile nearest-neighbor distances | $\text{DCR}_{\text{train}} \approx \text{DCR}_{\text{test}}$ | $\text{DCR}_{\text{train}} < 10^{-3}$ (Exact clone) |
| **Nearest Neighbor Distance Ratio (NNDR)** | Identify isolated memorized clusters | Synthetic points and real training points | Evaluates $d(s, \text{NN}_1) / d(s, \text{NN}_2)$ | $\text{NNDR} \approx 0.85 - 1.0$ | $\text{NNDR} < 0.20$ (Singling out) |
| **Attribute Inference** | Reconstruct sensitive biomarker (e.g., `cvd_risk`, `hba1c`) | Quasi-identifiers (age, gender, BMI, BP) | Trains GBDT on $D_{\text{syn}}$ to impute target | Majority class prior | Advantage $> 15\%$ over prior |
| **Canary Extraction** | Extract high-entropy outlier patient record | Black-box sample access to $D_{\text{syn}}$ | Injects extreme outlier into $D_{\text{train}}$, checks $D_{\text{syn}}$ | 0 copies / $\min d \ge \text{background}$ | $d(\text{canary}, D_{\text{syn}}) \le 0.25$ |

---

## 2. Formal Attack Formulations

### A. Membership Inference Attack (MIA)
Given a target record $x \in \mathcal{X}$ and synthetic dataset $S \sim \mathcal{M}(D)$, the adversary computes decision rule $\mathcal{A}(x, S) \in \{0, 1\}$ predicting whether $x \in D$. The membership advantage is defined as:
$$\text{Adv}(\mathcal{A}) = |\mathbb{P}[\mathcal{A}(x, S) = 1 \mid x \in D] - \mathbb{P}[\mathcal{A}(x, S) = 1 \mid x \notin D]|$$
For a model satisfying $(\epsilon, \delta)$-DP, the theoretical membership advantage is bounded by:
$$\text{Adv}(\mathcal{A}) \le e^\epsilon - 1 + 2\delta$$
At $\epsilon = 2.0, \delta = 10^{-5}$, empirical MIA accuracy must remain close to the random-guessing baseline of $50.0\%$.

### B. Distance to Closest Record (DCR)
For each synthetic record $s_j \in S$, its distance to the closest record in training dataset $D$ is:
$$\text{DCR}(s_j, D) = \min_{x_i \in D} \|s_j - x_i\|_2$$
If $\text{DCR}(s_j, D) \approx 0$, the generator has reproduced an exact training patient. The distribution of $\text{DCR}(S, D_{\text{train}})$ is benchmarked against $\text{DCR}(S, D_{\text{test}})$. A private generator must exhibit no significant shift towards training members:
$$\mathbb{E}[\text{DCR}(S, D_{\text{train}})] \approx \mathbb{E}[\text{DCR}(S, D_{\text{test}})]$$

---

## 3. Scientific Invariant on Empirical Attacks
> **Critical Scientific Principle:** A low empirical attack score (e.g. MIA AUC = 0.51) establishes that this *particular* adversary failed under these *specific* conditions. It DOES NOT prove complete privacy against all conceivable adversaries. Only the mathematical $(\epsilon, \delta)$ bound guarantees worst-case information leakage resistance.

