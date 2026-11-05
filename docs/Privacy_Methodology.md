# 🔒 Synthesizer-AI: Privacy Methodology & Mathematical Formalization

## 1. Privacy Unit & Adjacency Relations

- **Privacy Unit:** A single patient record $x_i \in \mathbb{R}^D$ containing demographic, physiological, and clinical biomarkers.
- **Adjacency Relation:**
  - **Unbounded Differential Privacy (Add/Remove):** Two datasets $D, D' \subset \mathcal{X}$ are adjacent ($D \sim D'$) if one can be formed by adding or removing exactly one patient record: $|D \Delta D'| = 1$.
  - **Bounded Differential Privacy (Replace):** Two datasets $D, D'$ with $|D| = |D'| = N$ are adjacent if they differ in at most one patient record: $|D \setminus D'| \le 1$.

In Synthesizer-AI, the primary theoretical guarantee is formulated under the bounded replace adjacency with sample size $N$.

---

## 2. Sensitivity Analysis & Gradient Clipping

Let $f: \mathcal{X}^N \to \mathbb{R}^K$ be a vector-valued query. The Global $L_2$ Sensitivity is defined as:
$$\Delta_2(f) = \max_{D \sim D'} \|f(D) - f(D')\|_2$$

### A. Mean Vector Sensitivity
For normalized patient vectors $x_i$ clipped to $\|x_i\|_2 \le C$, the empirical mean query is $\mu(D) = \frac{1}{N} \sum_{i=1}^N x_i$.
For adjacent datasets $D, D'$ differing in patient $x_N \to x_N'$:
$$\|\mu(D) - \mu(D')\|_2 = \frac{1}{N} \|x_N - x_N'\|_2 \le \frac{\|x_N\|_2 + \|x_N'\|_2}{N} \le \frac{2C}{N}$$
Under Add/Remove adjacency with fixed $N$, $\Delta_2(\mu) = \frac{C}{N}$.

### B. Covariance Matrix Sensitivity
For empirical covariance $\Sigma(D) = \frac{1}{N} \sum_{i=1}^N (x_i - \mu)(x_i - \mu)^T$, the matrix Frobenius norm sensitivity is bounded by:
$$\Delta_2(\Sigma) \le \frac{2 C^2}{N}$$

---

## 3. The Analytic Gaussian Mechanism (Balle & Wang, 2018)

Given target $(\epsilon, \delta)$ and global sensitivity $\Delta_2$, the Gaussian mechanism outputs:
$$\mathcal{M}(D) = f(D) + \mathcal{N}(0, \sigma^2 I_K)$$
The privacy loss random variable satisfies $(\epsilon, \delta)$-DP if and only if:
$$\delta \ge \Phi\left(\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2}\right) - e^\epsilon \Phi\left(-\frac{\Delta_2}{2\sigma} - \frac{\epsilon \sigma}{\Delta_2}\right)$$
Synthesizer-AI executes a monotonic binary search to find the minimal $\sigma^*$, avoiding loose asymptotic bounds like $\sigma \ge \Delta_2 \frac{\sqrt{2 \ln(1.25/\delta)}}{\epsilon}$.

---

## 4. Post-Processing Theorem Guarantee

Let $\mathcal{M}: \mathcal{X}^N \to \mathcal{Y}$ satisfy $(\epsilon, \delta)$-Differential Privacy. Let $g: \mathcal{Y} \to \mathcal{Z}$ be any data-independent algorithm. Then $g \circ \mathcal{M}$ satisfies $(\epsilon, \delta)$-Differential Privacy.

In Synthesizer-AI:
1. $\tilde{\mu}$ and $\tilde{\Sigma}$ are computed under $(\epsilon/2, \delta/2)$ and $(\epsilon/2, \delta/2)$ Gaussian mechanisms respectively.
2. By basic composition, $(\tilde{\mu}, \tilde{\Sigma})$ satisfies $(\epsilon, \delta)$-DP.
3. Positive Semi-Definite (PSD) projection via eigenvalue decomposition $\tilde{\Sigma} \to \tilde{\Sigma}_{\text{PSD}}$ is data-independent post-processing.
4. Sampling synthetic cohorts $S \sim \mathcal{N}(\tilde{\mu}, \tilde{\Sigma}_{\text{PSD}})$ is data-independent post-processing.
5. Inverting bounded features and discrete thresholding is data-independent post-processing.

Therefore, the entire synthetic dataset generation pipeline satisfies provable $(\epsilon, \delta)$-Differential Privacy.

