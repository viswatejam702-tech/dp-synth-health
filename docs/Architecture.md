# 🧬 Synthesizer-AI: Scientific Architecture & Systems Design

## 1. Executive Summary

**Synthesizer-AI** is a research-grade, differentially-private generative modeling platform designed for biomedical science, multi-institutional clinical trial pooling, and privacy-preserving machine learning. It provides mathematically verifiable $(\epsilon, \delta)$-Differential Privacy (DP) guarantees while preserving downstream predictive utility for clinical diagnostic tasks.

---

## 2. 8-Layer Scientific Architecture

```mermaid
flowchart TD
    subgraph Layer1["1. Clinical Ingestion & Schema Gate"]
        RAW[Raw Clinical Tabular Data] --> SCHEMA[ClinicalSchemaValidator]
        SCHEMA --> BOUNDS[Physiological Reference Bounds]
    end

    subgraph Layer2["2. Differential Privacy Engine"]
        BOUNDS --> PREPROC[RobustClinicalPreprocessor]
        PREPROC --> CLIP[PerSampleGradientClipper]
        CLIP --> GAUSS[AnalyticalGaussianMechanism]
        GAUSS --> RDP[RenyiDPAccountant & Ledger]
    end

    subgraph Layer3["3. Generative Synthesis"]
        GAUSS --> PSD[Positive Semi-Definite Cone Projection]
        PSD --> DPSYN[DifferentiallyPrivateSynthesizer]
        RAW -. Baseline .-> CTGAN[CTGANSynthesizer non-private]
        RAW -. Baseline .-> COPULA[GaussianCopulaSynthesizer non-private]
    end

    subgraph Layer4["4. Adversarial Attack Lab"]
        DPSYN --> SHADOW[Shadow Model MIA]
        DPSYN --> THRESH[Threshold Distance MIA]
        DPSYN --> DCR[DCR & NNDR Proximity Auditor]
        DPSYN --> ATTR[Attribute Inference Lab]
        DPSYN --> CANARY[Canary Insertion & Leakage Detector]
    end

    subgraph Layer5["5. Clinical Utility Evaluation"]
        DPSYN --> TSTR[TSTR Protocol: GB, RF, LR]
        RAW --> TRTR[TRTR Baseline Upper Bound]
        TSTR --> BOOTSTRAP[95% Bootstrap Confidence Intervals]
        TSTR --> CALIB[Expected Calibration Error ECE]
    end

    subgraph Layer6["6. Experiment Provenance & Auditing"]
        BOOTSTRAP --> EXPMGR[ExperimentManager]
        EXPMGR --> SHA256[SHA-256 Provenance Ledger]
        EXPMGR --> CERT[DPDP Act & HIPAA Audit Certificate]
    end

    subgraph Layer7["7. Hardened Enterprise API"]
        CERT --> FASTAPI[FastAPI ASGI Server]
        FASTAPI --> SHIELD[SecurityShieldMiddleware: Rate Limiting & Masking]
        FASTAPI --> UPLOAD[Isolated Magic-Byte Upload Validator]
    end

    subgraph Layer8["8. Interactive Research Studio"]
        FASTAPI --> UI[Synthesizer-AI Studio Dashboard]
        UI --> CHARTS[Dynamic Pareto Frontier & Epsilon Explorer]
    end
```

---

## 3. Data Flow & Security Boundaries

1. **Ingestion & Bounding**: Input data is screened through `ClinicalSchemaValidator`. Missing values are imputed with reference medians, and variables are projected into $[-1, 1]$ using fixed physiological reference ranges (e.g., Systolic BP $\in [80, 220]$, Glucose $\in [50, 320]$) rather than empirical sample extremes. This avoids data-dependent min/max privacy leakage.
2. **Sensitivity Bounding**: Each normalized patient record $x_i \in \mathbb{R}^D$ is clipped to $L_2$ norm $C$ (`clip_norm = 1.0`):
   $$\bar{x}_i = \frac{x_i}{\max\left(1, \frac{\|x_i\|_2}{C}\right)}$$
3. **Calibrated Perturbation**: Mean vector $\mu$ and covariance matrix $\Sigma$ are perturbed with independent spherical Gaussian noise calibrated via the Analytic Gaussian Mechanism (Balle & Wang, 2018).
4. **Post-Processing**: Noisy covariance $\tilde{\Sigma}$ is projected onto the Positive Semi-Definite cone $\mathbb{S}_+^D$ via eigenvalue decomposition. Synthetic records are sampled from $\mathcal{N}(\tilde{\mu}, \tilde{\Sigma})$ and inverted through the preprocessor.
5. **Attack & Utility Validation**: Synthetic data is simultaneously evaluated across the 7-vector Privacy Attack Lab and the dual TSTR utility benchmark against held-out real records.

