# Synthesizer-AI (`dp-synth-health`) — Production Readiness Audit

**Date:** 2026-12-29  
**Product Boundary:** Independent open-source tabular synthetic-data research workbench (no VISHVION services, identity, or credentials).  
**Baseline Test Run:** `pytest -q` → `29 passed, 1 failed` (`scratch/test_live_server.py` expects an active server on localhost).

## Confirmed Findings & Remediation Plan

| # | Severity | File & Symbol | Finding | Fix Applied |
|---|---|---|---|---|
| 1 | **CRITICAL** | `generators/privacy_engine.py:186` (`RenyiDPAccountant.rdp_subsampled_gaussian`) | Used simplified `(q^2 * alpha) / (2 * sigma^2)`, which underestimates true Poisson-subsampled Gaussian RDP for moderate `q` / small `sigma` / large `alpha`. | Replaced with exact log-sum-exp integer-order Poisson-subsampled Gaussian RDP bound (Mironov et al. 2019) + strict parameter validation (`q in [0,1]`, `sigma > 0`, `alpha > 1`). |
| 2 | **CRITICAL** | `generators/dp_generator.py:72` (`DifferentiallyPrivateSynthesizer.__init__`) | Used deterministic `seed=42` non-CSPRNG RNG for supposedly private Gaussian noise. | Defaulted private noise to `os.urandom(32)`-seeded CSPRNG (`use_csprng=True`). Fixed seed permitted only for explicit non-private/debug reproducibility with warning. |
| 3 | **CRITICAL** | `generators/dp_generator.py:95, 66-69` | `preprocessor.fit(df)` ran on private data without accounting; unused DP-SGD params (`steps`, `sample_rate`, `MomentsAccountant`) sat alongside an Analytic Gaussian mean/covariance release. | Decoupled mechanism provenance, added explicit `privacy_status` (`UNVERIFIED` when data-dependent preprocessing is used; honest `"Analytic Gaussian Mean/Covariance Release"` label). |
| 4 | **CRITICAL** | `serving/server.py:132-136` (`user_login`) | Hard-coded demo credentials (`scientist@synthesizer.ai` / `ScientistPass2026!`) returning static fake token `"syn_auth_jwt_token_validated"`. | Removed hard-coded credentials; replaced with PBKDF2-SHA256 salted hashing (`hmac.compare_digest`) + HMAC-SHA256 signed tokens. |
| 5 | **CRITICAL** | `serving/server.py:149-157` (`user_register`) | Registration endpoint neither hashed passwords nor stored accounts. | Persists hashed users in server-side auth store (rejecting duplicate accounts). |
| 6 | **HIGH** | `serving/server.py:68-74` | `CORSMiddleware` set `allow_origins=["*"]` with `allow_credentials=True`. | Restricted to `CORS_ALLOWED_ORIGINS` env list (safe default: localhost origins only). |
| 7 | **HIGH** | `serving/server.py:88-116, 192, 396-432` | Fabricated `CLUSTER_JOBS` (`"CUDA A100"`) and `"GPU A100x4 (Emulated Acceleration)"`. | Removed fabricated GPU/cluster jobs; `/v1/health` reports honest runtime hardware and `/v1/cluster/jobs` returns persisted `ExperimentManager` runs. |
| 8 | **HIGH** | `serving/server.py:285, 322-334, 346-350, 379-385` | Claimed `"Safe (Certified)"`, `"dpdp_compliant": True` based solely on `epsilon <= 2.0`, and injected hardcoded `96.0% / 0.718 / 0.512` metrics into AI Scientist report. | Replaced with explicit states (`FORMAL_DP`, `EMPIRICAL_PRIVACY_TEST_ONLY`, `NON_PRIVATE_BASELINE`, `UNVERIFIED`, `FAILED`); removed hardcoded metrics and ungrounded compliance claims. |
| 9 | **MEDIUM** | `serving/server.py` (missing endpoints) | Missing `/health/live`, `/health/ready`, and SSRF-safe live web research endpoint (`SEARXNG_BASE_URL`). | Added `/health/live`, `/health/ready`, and `/v1/research/query` with strict DNS/IP SSRF blocking and honest unconfigured fallback. |

## Known Limitations (Deliberately Not Claimed)
- **Independent Expert DP Review:** Full formal DP certification requires independent mathematical review and public/domain-fixed preprocessing bounds (`preprocessor.fit(df)` on private data marks releases `UNVERIFIED`).
- **Self-Hosted Search/Vector Services:** SearXNG, Crawl4AI, and Qdrant are wired via environment URLs (`SEARXNG_BASE_URL`, `QDRANT_URL`, `CRAWL4AI_BASE_URL`) and `docker-compose.yml`; when unset on serverless hosting, `/v1/research/query` reports `search_performed: false` honestly with zero fabricated citations.
- **Persistent Multi-Instance Auth Store:** Production multi-replica deployments should back the auth store and privacy ledger with PostgreSQL.
