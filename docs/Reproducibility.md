# 🔁 Synthesizer-AI: Reproducibility & Provenance Standard

## 1. Reproducibility Principles

All scientific results produced by **Synthesizer-AI** are strictly reproducible under deterministic pseudo-random number generator (PRNG) seeding and pinned dependency versions.

---

## 2. Environment Specification

- **Runtime:** Python 3.10+ (tested on Python 3.10.11 / 3.11 / 3.12)
- **Primary Dependencies:**
  - `numpy >= 1.26.0, < 3.0.0`
  - `pandas >= 2.1.0, < 3.0.0`
  - `scikit-learn >= 1.4.0, < 2.0.0`
  - `scipy >= 1.11.0, < 2.0.0`
  - `fastapi >= 0.110.0, < 0.120.0`
  - `uvicorn >= 0.30.0, < 0.35.0`

---

## 3. Deterministic Seed Controls

All random processes in the pipeline are parameterized with explicit seeds:
- `random_state = 42` for train/test splitting in `ClinicalDataLoader`.
- `random_state = 42` for generator fitting and multivariate sampling in `DifferentiallyPrivateSynthesizer`.
- `random_state = 42` for downstream classifier initialization in `HistGradientBoostingClassifier`, `RandomForestClassifier`.
- `random_state = 42` for shadow membership inference attack models.

---

## 4. Cryptographic Provenance Ledger

Every experiment recorded by `ExperimentManager` computes:
1. **Dataset SHA-256 Digest:** Cryptographic hash of the exact training dataframe bytes.
2. **Model State SHA-256 Digest:** Cryptographic hash of the serialized differential privacy parameters, noise multipliers, and PSD covariance eigenvalues.
3. **Hardware Telemetry:** OS, Python build, CPU processor architecture, and pinned package versions.

---

## 5. Reproduction Commands

To independently reproduce the entire empirical benchmark and regenerate `results.json` and `results.md`:
```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run deterministic unit test suite (24 tests)
python -m unittest discover tests

# 3. Execute dual utility & privacy benchmark
python benchmark_suite.py
```
The benchmark will print live execution metrics and write verified outputs to `results.json`.

