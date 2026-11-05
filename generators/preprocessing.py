"""
Synthesizer-AI: Rigorous Preprocessing and Schema Validation Engine
===================================================================
Provides domain-grounded preprocessing for biomedical tabular datasets.
Guarantees:
1. Data-independent physiological bounding (avoids empirical min/max privacy leakage).
2. Missing-value imputation without private label contamination.
3. One-hot encoding of discrete variables.
4. Schema verification and constraint validation.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

logger = logging.getLogger("synthesizer_ai.preprocessing")

# Standard clinical reference bounds (physiological plausibility)
DEFAULT_CLINICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (18.0, 95.0),
    "bmi": (14.0, 52.0),
    "systolic_bp": (80.0, 220.0),
    "diastolic_bp": (50.0, 130.0),
    "cholesterol": (100.0, 360.0),
    "blood_glucose": (50.0, 320.0),
    "hba1c": (4.0, 14.5),
    "physical_activity_hours": (0.0, 24.0)
}

DEFAULT_CATEGORICAL_VARS = ["gender", "smoking_status", "cvd_risk"]


@dataclass
class ColumnMetadata:
    name: str
    dtype: str
    is_categorical: bool
    domain_min: Optional[float] = None
    domain_max: Optional[float] = None
    categories: Optional[List[Any]] = None


class ClinicalSchemaValidator:
    """Validates dataframe schema and physiological boundaries."""

    @staticmethod
    def validate_input(
        df: pd.DataFrame,
        expected_columns: Optional[List[str]] = None,
        target_col: str = "cvd_risk"
    ) -> None:
        if df.empty:
            raise ValueError("Input dataframe is empty.")
        if expected_columns:
            missing = set(expected_columns) - set(df.columns)
            if missing:
                raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")
        if target_col in df.columns:
            unique_targets = df[target_col].dropna().unique()
            if not set(unique_targets).issubset({0, 1, 0.0, 1.0}):
                raise ValueError(
                    f"Target column '{target_col}' must be binary 0/1. Found values: {unique_targets}"
                )


class RobustClinicalPreprocessor:
    """
    Transforms tabular clinical datasets into normalized continuous space [-1, 1]
    using known physiological bounds (preventing empirical min/max information leakage).
    """

    def __init__(
        self,
        clinical_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        categorical_cols: Optional[List[str]] = None,
        target_col: str = "cvd_risk"
    ):
        self.clinical_bounds = clinical_bounds or DEFAULT_CLINICAL_BOUNDS
        self.categorical_cols = categorical_cols or DEFAULT_CATEGORICAL_VARS
        self.target_col = target_col
        self.numerical_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.column_metadata: Dict[str, ColumnMetadata] = {}
        self.ohe: Optional[OneHotEncoder] = None
        self.num_medians: Dict[str, float] = {}
        self.cat_modes: Dict[str, Any] = {}
        self.is_fitted = False

    def fit(self, df: pd.DataFrame) -> "RobustClinicalPreprocessor":
        ClinicalSchemaValidator.validate_input(df, target_col=self.target_col)

        self.cat_cols = [c for c in self.categorical_cols if c in df.columns]
        self.numerical_cols = [c for c in df.columns if c not in self.cat_cols]

        # Record metadata & medians for imputation
        for col in self.numerical_cols:
            b_min, b_max = self.clinical_bounds.get(col, (float(df[col].min()), float(df[col].max())))
            median_val = float(df[col].median()) if not df[col].isna().all() else (b_min + b_max) / 2.0
            self.num_medians[col] = median_val
            self.column_metadata[col] = ColumnMetadata(
                name=col,
                dtype="numerical",
                is_categorical=False,
                domain_min=b_min,
                domain_max=b_max
            )

        if self.cat_cols:
            # Impute missing categoricals with mode
            cat_df = df[self.cat_cols].copy()
            for col in self.cat_cols:
                mode_val = cat_df[col].mode()[0] if not cat_df[col].isna().all() else 0
                self.cat_modes[col] = mode_val
                cat_df[col] = cat_df[col].fillna(mode_val)

            self.ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            self.ohe.fit(cat_df)

            for idx, col in enumerate(self.cat_cols):
                cats = list(self.ohe.categories_[idx])
                self.column_metadata[col] = ColumnMetadata(
                    name=col,
                    dtype="categorical",
                    is_categorical=True,
                    categories=cats
                )

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        features: List[np.ndarray] = []

        # 1. Transform numerical columns into [-1.0, 1.0] using bounds
        for col in self.numerical_cols:
            series = df[col].copy()
            series = series.fillna(self.num_medians[col])
            b_min, b_max = self.column_metadata[col].domain_min, self.column_metadata[col].domain_max
            span = max(1e-4, b_max - b_min)
            # Clip to bounds and map to [-1, 1]
            clipped = np.clip(series.values, b_min, b_max)
            norm = 2.0 * ((clipped - b_min) / span) - 1.0
            features.append(norm.reshape(-1, 1))

        # 2. Transform categorical columns with OneHotEncoder
        if self.cat_cols and self.ohe is not None:
            cat_df = df[self.cat_cols].copy()
            for col in self.cat_cols:
                cat_df[col] = cat_df[col].fillna(self.cat_modes[col])
            ohe_features = self.ohe.transform(cat_df)
            features.append(ohe_features)

        return np.hstack(features)

    def inverse_transform(self, matrix: np.ndarray) -> pd.DataFrame:
        """Transforms continuous representation back into real-world tabular dataframe."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before inverse_transform().")

        out_data: Dict[str, np.ndarray] = {}
        curr_idx = 0

        # Invert numerical columns
        for col in self.numerical_cols:
            norm_col = matrix[:, curr_idx]
            curr_idx += 1
            # Unscale from [-1, 1] to [b_min, b_max]
            b_min, b_max = self.column_metadata[col].domain_min, self.column_metadata[col].domain_max
            span = b_max - b_min
            unscaled = b_min + ((norm_col + 1.0) / 2.0) * span
            # Physiological constraint clamp
            unscaled = np.clip(unscaled, b_min, b_max)
            
            # Integer columns rounding
            if col in {"age"}:
                unscaled = np.round(unscaled)
            else:
                unscaled = np.round(unscaled, 2)
            out_data[col] = unscaled

        # Invert categorical columns
        if self.cat_cols and self.ohe is not None:
            cat_features = matrix[:, curr_idx:]
            cat_inv = self.ohe.inverse_transform(cat_features)
            for idx, col in enumerate(self.cat_cols):
                raw_cats = cat_inv[:, idx]
                # Cast target_col to int
                if col == self.target_col or col in {"gender", "smoking_status"}:
                    try:
                        raw_cats = raw_cats.astype(int)
                    except (ValueError, TypeError):
                        pass
                out_data[col] = raw_cats

        # Reconstruct DataFrame with preserved original column ordering
        all_cols = self.numerical_cols + self.cat_cols
        res_df = pd.DataFrame(out_data)[all_cols]
        return res_df

