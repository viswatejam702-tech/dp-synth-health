"""
Synthesizer-AI: Experiment Management & Provenance Engine
=========================================================
Tracks complete provenance, cryptographic hashes, and execution telemetry for every
privacy-preserving generative modeling experiment.

Records:
1. Dataset identifier, version, and SHA-256 data hash.
2. Model hyperparams, clipping norm, privacy parameters (epsilon, delta).
3. Random seed and deterministic PRNG configuration.
4. System telemetry: CPU, OS, Python version, library versions (numpy, pandas, sklearn, scipy).
5. Downstream utility and empirical privacy attack metrics.
6. SHA-256 model parameter hash.
7. Machine-readable JSON provenance reports.
"""

import os
import sys
import json
import time
import hashlib
import platform
import logging
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger("synthesizer_ai.experiments")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENT_STORAGE_DIR = os.path.join(BASE_DIR, "workspace", "experiments")
os.makedirs(EXPERIMENT_STORAGE_DIR, exist_ok=True)


def compute_dataframe_sha256(df: pd.DataFrame) -> str:
    """Computes deterministic SHA-256 hash of a dataframe's content."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def compute_model_artifact_hash(model_params: Dict[str, Any]) -> str:
    """Computes cryptographic hash of serializable model state."""
    serialized = json.dumps(model_params, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def get_environment_metadata() -> Dict[str, str]:
    """Captures operating environment and pinned package versions."""
    import sklearn
    import scipy

    return {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "processor": platform.processor() or "x86_64",
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "scipy_version": scipy.__version__
    }


@dataclass
class ExperimentRecord:
    experiment_id: str
    timestamp: str
    dataset_name: str
    dataset_version: str
    dataset_sha256: str
    model_name: str
    is_differentially_private: bool
    privacy_parameters: Dict[str, Any]
    random_seed: int
    training_duration_seconds: float
    hardware_telemetry: Dict[str, str]
    utility_metrics: Dict[str, Any]
    privacy_attack_metrics: Dict[str, Any]
    model_artifact_hash: str


class ExperimentManager:
    """
    Manages experiment lifecycle, execution logging, and JSON report generation.
    """

    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or EXPERIMENT_STORAGE_DIR
        os.makedirs(self.storage_dir, exist_ok=True)

    def log_experiment(
        self,
        experiment_id: str,
        train_df: pd.DataFrame,
        model,
        utility_results: Dict[str, Any],
        privacy_results: Dict[str, Any],
        training_duration_sec: float,
        dataset_name: str = "cardio_metabolic_clinical_registry",
        dataset_version: str = "v1.0-standardized",
        seed: int = 42
    ) -> ExperimentRecord:
        """Records and saves an immutable experiment provenance entry."""
        data_hash = compute_dataframe_sha256(train_df)
        env_meta = get_environment_metadata()

        # Extract model state for artifact hashing
        model_state = {
            "name": getattr(model, "name", "unknown_model"),
            "epsilon": getattr(model, "epsilon", None),
            "delta": getattr(model, "delta", None),
            "clip_norm": getattr(model, "clip_norm", None)
        }
        if hasattr(model, "dp_mean") and model.dp_mean is not None:
            model_state["dp_mean_digest"] = hashlib.sha256(model.dp_mean.tobytes()).hexdigest()
        if hasattr(model, "dp_cov") and model.dp_cov is not None:
            model_state["dp_cov_digest"] = hashlib.sha256(model.dp_cov.tobytes()).hexdigest()

        artifact_hash = compute_model_artifact_hash(model_state)

        record = ExperimentRecord(
            experiment_id=experiment_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            dataset_sha256=data_hash,
            model_name=getattr(model, "name", "unknown"),
            is_differentially_private=getattr(model, "epsilon", None) is not None and getattr(model, "epsilon") < float("inf"),
            privacy_parameters={
                "epsilon": getattr(model, "epsilon", float("inf")),
                "delta": getattr(model, "delta", 0.0),
                "clip_norm": getattr(model, "clip_norm", None),
                "steps": getattr(model, "steps", None),
                "sample_rate": getattr(model, "sample_rate", None)
            },
            random_seed=seed,
            training_duration_seconds=round(training_duration_sec, 3),
            hardware_telemetry=env_meta,
            utility_metrics=utility_results,
            privacy_attack_metrics=privacy_results,
            model_artifact_hash=artifact_hash
        )

        out_path = os.path.join(self.storage_dir, f"{experiment_id}.json")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(asdict(record), f, indent=2)
            logger.info(f"Experiment {experiment_id} saved to {out_path}")
        except OSError as e:
            logger.warning(f"Failed to persist experiment log {out_path}: {e}")

        return record

    def list_experiments(self) -> List[Dict[str, Any]]:
        """Lists all recorded experiments in the storage directory."""
        experiments = []
        if not os.path.exists(self.storage_dir):
            return []
        for fname in sorted(os.listdir(self.storage_dir)):
            if fname.endswith(".json"):
                fpath = os.path.join(self.storage_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        experiments.append(data)
                except Exception:
                    pass
        return experiments

