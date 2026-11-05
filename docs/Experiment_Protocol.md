# 🔬 Synthesizer-AI: Empirical Experiment & Evaluation Protocol

## 1. Experimental Objectives

The purpose of the Synthesizer-AI evaluation protocol is to empirically map the **Privacy-Utility Pareto Frontier** across multiple privacy budgets $\epsilon \in \{0.1, 0.5, 1.0, 2.0, 5.0, 10.0, \infty\}$.

---

## 2. Dataset Protocol: Cardio-Metabolic Clinical Cohort

- **Total Cohort Size:** $N = 1,200$ synthetic patient records generated from physiological distributions.
- **Train / Test Partition:**
  - $D_{\text{train}}$: 900 records (75%) used strictly for fitting generative models.
  - $D_{\text{test}}$: 300 records (25%) held out strictly for downstream evaluation.
- **Clinical Target:** Binary Cardiovascular Disease Risk (`cvd_risk` $\in \{0, 1\}$).
- **Continuous Biomarkers:** Systolic Blood Pressure, Diastolic BP, BMI, Fasting Blood Glucose, HbA1c, Age, Cholesterol, Physical Activity Hours.
- **Categorical Factors:** Biological Sex (`gender` $\in \{0, 1\}$), Smoking Status (`smoking_status` $\in \{0, 1, 2\}$).

---

## 3. Evaluation Pipelines

### A. Gold Standard Baseline: Train Real, Test Real (TRTR)
- Downstream diagnostic classifiers (HistGradientBoosting, Random Forest, Logistic Regression) are trained directly on $D_{\text{train}}$ and evaluated on $D_{\text{test}}$.
- The resulting ROC-AUC and Accuracy establish the empirical **Gold Standard Performance Upper Bound** $\text{AUC}_{\text{TRTR}} = 0.7483$.

### B. Synthetic Evaluation: Train Synthetic, Test Real (TSTR)
- Candidate generator $\mathcal{G}$ is fitted on $D_{\text{train}}$.
- Generator samples synthetic dataset $D_{\text{syn}}$ with $|D_{\text{syn}}| = |D_{\text{train}}| = 900$.
- Downstream classifiers are trained *strictly* on $D_{\text{syn}}$, and evaluated on the *identical* real held-out test set $D_{\text{test}}$.
- **Metrics Recorded:**
  - TSTR ROC-AUC and 95% Bootstrap Confidence Interval $[L, U]$.
  - TSTR Accuracy, F1-Score, Precision, Recall.
  - Expected Calibration Error (ECE) across 10 probability bins.
  - Utility Gap: $\Delta\text{AUC} = \text{AUC}_{\text{TRTR}} - \text{AUC}_{\text{TSTR}}$.
  - Relative Utility Retention: $\frac{\text{AUC}_{\text{TSTR}}}{\text{AUC}_{\text{TRTR}}} \times 100\%$.

### C. Adversarial Privacy Evaluation (MIA, DCR, NNDR)
- **Shadow MIA:** 5-fold cross-validated shadow Random Forest distinguishing member records in $D_{\text{train}}$ from non-member records in $D_{\text{test}}$ based on distance vectors to $D_{\text{syn}}$.
- **DCR & NNDR:** Euclidean distance to 1st and 2nd nearest neighbors in normalized continuous space. 5th-percentile distances $p_5(D_{\text{train}})$ vs $p_5(D_{\text{test}})$ are monitored to rule out data regurgitation.

