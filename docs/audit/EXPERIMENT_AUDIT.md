# SYNTHESIZER-AI — Experiment Audit (Phase 0)

- Recorded empirical results in `README.md` / `results.md` / `results.json`:
  - TRTR baseline ROC-AUC: `0.748`
  - Gaussian Copula (`ε = ∞`): TSTR `0.744` (non-private)
  - Synthesizer-AI (`ε = 2.0`): TSTR `0.718` (96.0% relative utility), MIA Acc `51.2%`
- **Epistemic Limitation:** Empirical MIA accuracy near `50%` does **not** prove absence of leakage against stronger or auxiliary-information attackers; always pair empirical attacks with formal mechanism accounting and stated threat models.
