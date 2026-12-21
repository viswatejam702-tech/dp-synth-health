"""
SYNTHESIZER-AI — Privacy Guarantee Registry & Dataset Release Governance.

Enforces explicit release lifecycle:
  CREATED -> VALIDATION_PENDING -> PRIVACY_REVIEW -> UTILITY_REVIEW
  -> APPROVAL_REQUIRED -> APPROVED -> EXPORTED

Strict Honesty Rules:
  - Ordinary CTGAN or Gaussian Copula output is ALWAYS labeled `non_private_synthetic`.
  - Formal DP guarantee requires explicit `mechanism`, `epsilon`, `delta`, `accountant`,
    and `preprocessing_covered` declaration.
  - Exports require explicit human approval (`reviewer_approved=True`).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class ReleaseState(str, Enum):
    CREATED = "CREATED"
    VALIDATION_PENDING = "VALIDATION_PENDING"
    PRIVACY_REVIEW = "PRIVACY_REVIEW"
    UTILITY_REVIEW = "UTILITY_REVIEW"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    APPROVED = "APPROVED"
    EXPORTED = "EXPORTED"


ALLOWED_RELEASE_TRANSITIONS: Dict[ReleaseState, List[ReleaseState]] = {
    ReleaseState.CREATED: [ReleaseState.VALIDATION_PENDING],
    ReleaseState.VALIDATION_PENDING: [ReleaseState.PRIVACY_REVIEW],
    ReleaseState.PRIVACY_REVIEW: [ReleaseState.UTILITY_REVIEW],
    ReleaseState.UTILITY_REVIEW: [ReleaseState.APPROVAL_REQUIRED],
    ReleaseState.APPROVAL_REQUIRED: [ReleaseState.APPROVED],
    ReleaseState.APPROVED: [ReleaseState.EXPORTED],
    ReleaseState.EXPORTED: [],
}


@dataclass
class PrivacyGuaranteeManifest:
    algorithm: str
    privacy_status: str  # non_private_synthetic | formal_dp_partial | formal_dp_end_to_end
    privacy_unit: str
    adjacency_relation: str
    epsilon: Optional[float]
    delta: Optional[float]
    accountant: Optional[str]
    preprocessing_covered: bool
    excluded_stages: List[str] = field(default_factory=list)
    manifest_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_privacy_guarantee_manifest(
    *,
    algorithm: str,
    dp_mechanism_used: bool,
    privacy_unit: str = "single_record",
    adjacency_relation: str = "add_remove",
    epsilon: Optional[float] = None,
    delta: Optional[float] = None,
    accountant: Optional[str] = None,
    preprocessing_covered: bool = False,
    excluded_stages: Optional[List[str]] = None,
) -> PrivacyGuaranteeManifest:
    algo = algorithm.strip().lower()
    excluded = list(excluded_stages or [])

    if not dp_mechanism_used or algo in ("ctgan", "gaussian_copula") and epsilon is None:
        status = "non_private_synthetic"
        epsilon = None
        delta = None
        accountant = None
        preprocessing_covered = False
        if "entire_non_private_generation" not in excluded:
            excluded.append("entire_non_private_generation")
    else:
        if epsilon is None or delta is None or not accountant:
            raise ValueError("Formal DP status requires epsilon, delta, and accountant name.")
        if epsilon <= 0 or not (0 < delta < 1):
            raise ValueError("epsilon must be > 0 and delta must be in (0, 1).")
        status = "formal_dp_end_to_end" if (preprocessing_covered and not excluded) else "formal_dp_partial"

    payload = {
        "algorithm": algo,
        "privacy_status": status,
        "privacy_unit": privacy_unit,
        "adjacency_relation": adjacency_relation,
        "epsilon": epsilon,
        "delta": delta,
        "accountant": accountant,
        "preprocessing_covered": preprocessing_covered,
        "excluded_stages": excluded,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return PrivacyGuaranteeManifest(**payload, manifest_sha256=digest)


class ReleaseRecord:
    """Tracks a synthetic dataset through mandatory human-gated release stages."""

    def __init__(self, *, dataset_id: str, tenant_id: str, manifest: PrivacyGuaranteeManifest) -> None:
        if not dataset_id or not tenant_id:
            raise ValueError("dataset_id and tenant_id are required")
        self.release_id = f"rel_{uuid.uuid4().hex[:10]}"
        self.dataset_id = dataset_id
        self.tenant_id = tenant_id
        self.manifest = manifest
        self.state = ReleaseState.CREATED
        self.reviewer_id: Optional[str] = None
        self.history: List[Dict[str, Any]] = [
            {"state": self.state.value, "at": datetime.now(timezone.utc).isoformat()}
        ]

    def transition(self, next_state: ReleaseState, *, reviewer_id: Optional[str] = None, reviewer_approved: bool = False) -> ReleaseState:
        if next_state not in ALLOWED_RELEASE_TRANSITIONS[self.state]:
            raise ValueError(f"Invalid release transition: {self.state.value} -> {next_state.value}")
        if next_state == ReleaseState.APPROVED:
            if not reviewer_approved or not reviewer_id:
                raise PermissionError("Release approval requires explicit reviewer_approved=True and reviewer_id.")
            self.reviewer_id = reviewer_id
        self.state = next_state
        self.history.append(
            {
                "state": self.state.value,
                "reviewer_id": reviewer_id,
                "at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return self.state

    def to_dict(self) -> Dict[str, Any]:
        return {
            "release_id": self.release_id,
            "dataset_id": self.dataset_id,
            "tenant_id": self.tenant_id,
            "state": self.state.value,
            "reviewer_id": self.reviewer_id,
            "privacy_manifest": self.manifest.to_dict(),
            "legal_compliance_notice": "Technical controls do not constitute automatic HIPAA/GDPR/DPDP certification.",
            "history": self.history,
        }
