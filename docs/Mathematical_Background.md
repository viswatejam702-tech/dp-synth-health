# 📐 Synthesizer-AI: Mathematical Foundations of Differential Privacy

## 1. Classical Differential Privacy Definitions

### Definition 1.1: $(\epsilon, \delta)$-Differential Privacy (Dwork et al., 2006)
A randomized algorithm $\mathcal{M}: \mathcal{D} \to \mathcal{S}$ satisfies $(\epsilon, \delta)$-Differential Privacy if for all adjacent datasets $D, D' \in \mathcal{D}$ differing on at most one individual, and for all measurable subsets $S \subseteq \mathcal{S}$:
$$\mathbb{P}[\mathcal{M}(D) \in S] \le e^\epsilon \cdot \mathbb{P}[\mathcal{M}(D') \in S] + \delta$$

- $\epsilon > 0$ represents the privacy budget (maximum multiplicative information leakage).
- $\delta \in (0, 1)$ represents the failure probability (probability that strict $\epsilon$-DP fails). Typically $\delta \ll \frac{1}{N}$.

---

## 2. Rényi Differential Privacy (RDP) (Mironov, 2017)

### Definition 2.1: Rényi Divergence
For two probability distributions $P$ and $Q$ over space $\Omega$, the Rényi divergence of order $\alpha > 1$ is:
$$D_\alpha(P \| Q) = \frac{1}{\alpha - 1} \ln \int_\Omega P(x)^\alpha Q(x)^{1-\alpha} dx$$

### Definition 2.2: $(\alpha, \rho)$-RDP
A mechanism $\mathcal{M}$ satisfies $(\alpha, \rho)$-RDP if for all adjacent $D \sim D'$:
$$D_\alpha(\mathcal{M}(D) \| \mathcal{M}(D')) \le \rho$$

### Theorem 2.1: RDP Composition
If $\mathcal{M}_1$ satisfies $(\alpha, \rho_1)$-RDP and $\mathcal{M}_2$ satisfies $(\alpha, \rho_2)$-RDP, the composed mechanism $(\mathcal{M}_1, \mathcal{M}_2)$ satisfies:
$$(\alpha, \rho_1 + \rho_2)\text{-RDP}$$

### Theorem 2.2: RDP to $(\epsilon, \delta)$-DP Conversion
If $\mathcal{M}$ satisfies $(\alpha, \rho(\alpha))$-RDP for a set of orders $\alpha \in \mathcal{A}$, then for any given $\delta \in (0, 1)$, $\mathcal{M}$ satisfies $(\epsilon, \delta)$-DP with:
$$\epsilon(\delta) = \min_{\alpha \in \mathcal{A}} \left[ \rho(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right]$$

---

## 3. Subsampled Gaussian Mechanism (Wang et al., 2019)

Let $\mathcal{M}$ be a mechanism that Poisson-subsamples dataset $D$ with probability $q \in (0, 1)$, computes query $f$ with sensitivity $\Delta_2$, and adds noise $\mathcal{N}(0, \sigma^2 I)$.
For integer order $\alpha \ge 2$, the RDP bound is tightly bounded by:
$$D_\alpha(\mathcal{M}(D) \| \mathcal{M}(D')) \le \frac{1}{\alpha - 1} \ln \left( (1-q)^\alpha + \alpha q (1-q)^{\alpha-1} e^{\frac{\alpha - 1}{2\sigma^2}} + \sum_{j=2}^\alpha \binom{\alpha}{j} q^j (1-q)^{\alpha-j} e^{\frac{j(j-1)}{2\sigma^2}} \right)$$
For small $q$, the second-order expansion yields:
$$D_\alpha \le \frac{q^2 \alpha}{2 \sigma^2} + \mathcal{O}(q^3)$$
This enables tight tracking of privacy budget expenditure across hundreds of iterative DP-SGD optimization steps.

