# SYNTHESIZER-AI — Data Pipeline Audit (Phase 0)

- `data/data_loader.py` and `generators/preprocessing.py` handle tabular loading and normalization for `data/real_patient_records.csv`.
- **Important Privacy Note:** Summary statistics (means, mins, maxes, rare category counts) computed during profiling can leak private information if released externally without DP protection. Internal trusted profiling must be clearly separated from externally released statistics.
- **Preservation:** `data/real_patient_records.csv` and existing benchmark scripts remain untouched.
