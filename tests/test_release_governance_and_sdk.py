"""Tests for Release Governance, Privacy Guarantee Registry, RDP Monotonicity & SDK."""

from __future__ import annotations

import pytest

from compliance.release_governance import (
    ReleaseRecord,
    ReleaseState,
    build_privacy_guarantee_manifest,
)
from generators.privacy_accountant import MomentsAccountant
from sdk.synthesizer_client import SynthesizerClient


def test_non_private_generators_never_labeled_dp():
    m = build_privacy_guarantee_manifest(algorithm="gaussian_copula", dp_mechanism_used=False)
    assert m.privacy_status == "non_private_synthetic"
    assert m.epsilon is None
    assert m.manifest_sha256


def test_formal_dp_partial_vs_end_to_end():
    partial = build_privacy_guarantee_manifest(
        algorithm="dp_sgd",
        dp_mechanism_used=True,
        epsilon=2.0,
        delta=1e-5,
        accountant="rdp_mironov_2017",
        preprocessing_covered=False,
        excluded_stages=["data_dependent_scaler"],
    )
    assert partial.privacy_status == "formal_dp_partial"

    full = build_privacy_guarantee_manifest(
        algorithm="dp_sgd",
        dp_mechanism_used=True,
        epsilon=2.0,
        delta=1e-5,
        accountant="rdp_mironov_2017",
        preprocessing_covered=True,
        excluded_stages=[],
    )
    assert full.privacy_status == "formal_dp_end_to_end"


def test_release_governance_requires_human_approval():
    m = build_privacy_guarantee_manifest(algorithm="ctgan", dp_mechanism_used=False)
    rec = ReleaseRecord(dataset_id="ds_1", tenant_id="tenant_a", manifest=m)
    rec.transition(ReleaseState.VALIDATION_PENDING)
    rec.transition(ReleaseState.PRIVACY_REVIEW)
    rec.transition(ReleaseState.UTILITY_REVIEW)
    rec.transition(ReleaseState.APPROVAL_REQUIRED)

    with pytest.raises(PermissionError):
        rec.transition(ReleaseState.APPROVED, reviewer_id=None, reviewer_approved=False)

    rec.transition(ReleaseState.APPROVED, reviewer_id="rev_01", reviewer_approved=True)
    rec.transition(ReleaseState.EXPORTED)
    assert rec.state == ReleaseState.EXPORTED


def test_rdp_accountant_monotonic_in_steps_and_noise():
    acc = MomentsAccountant(target_delta=1e-5)
    eps_10 = acc.get_epsilon(steps=10, noise_multiplier=1.2, sample_rate=0.05)
    eps_50 = acc.get_epsilon(steps=50, noise_multiplier=1.2, sample_rate=0.05)
    eps_low_noise = acc.get_epsilon(steps=50, noise_multiplier=0.8, sample_rate=0.05)

    assert eps_50 > eps_10 > 0.0
    assert eps_low_noise > eps_50


def test_sdk_client_interface():
    c = SynthesizerClient(base_url="https://example.com", api_key="test")
    assert callable(c.health)
    assert callable(c.list_experiments)
    assert callable(c.run_synthetic_job)
