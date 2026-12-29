"""
Synthesizer-AI: Privacy Correctness, Honesty & Security Regression Suite
========================================================================
Tests:
1. RenyiDPAccountant exact Poisson-subsampled Gaussian monotonicity & bounds.
2. DifferentiallyPrivateSynthesizer CSPRNG entropy & honest provenance metadata.
3. Removal of hardcoded demo credentials & working PBKDF2 register -> login flow.
4. Removal of fabricated GPU/CUDA cluster claims & honest /health/live, /health/ready.
5. Removal of false DPDP/HIPAA certifications and hardcoded report/certificate metrics.
6. SSRF blocking and zero fabricated citations in POST /v1/research/query.
"""

import os
import uuid
import unittest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from generators.privacy_engine import RenyiDPAccountant
from generators.dp_generator import DifferentiallyPrivateSynthesizer
from serving.server import app, validate_safe_url
from serving.security import limiter


class TestPrivacyHonestyAndSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_rdp_subsampled_gaussian_monotonicity_and_validation(self):
        acc = RenyiDPAccountant()
        r_low_sigma = acc.rdp_subsampled_gaussian(q=0.1, sigma=1.0, alpha=4)
        r_high_sigma = acc.rdp_subsampled_gaussian(q=0.1, sigma=2.0, alpha=4)
        self.assertGreater(r_low_sigma, r_high_sigma)
        self.assertGreater(r_high_sigma, 0.0)

        # More steps => higher epsilon
        eps_10 = acc.get_epsilon({4: 10 * r_high_sigma}, delta=1e-5)
        eps_50 = acc.get_epsilon({4: 50 * r_high_sigma}, delta=1e-5)
        self.assertGreater(eps_50, eps_10)

        # q == 0.0 has zero sampling => zero privacy loss
        self.assertEqual(acc.rdp_subsampled_gaussian(q=0.0, sigma=1.0, alpha=4), 0.0)

        # Invalid parameters rejected
        with self.assertRaises(ValueError):
            acc.rdp_subsampled_gaussian(q=-0.1, sigma=1.0, alpha=4)
        with self.assertRaises(ValueError):
            acc.rdp_subsampled_gaussian(q=1.5, sigma=1.0, alpha=4)
        with self.assertRaises(ValueError):
            acc.rdp_subsampled_gaussian(q=0.1, sigma=0.0, alpha=4)
        with self.assertRaises(ValueError):
            acc.rdp_subsampled_gaussian(q=0.1, sigma=1.0, alpha=1.0)

    def test_dp_synthesizer_uses_csprng_and_unverified_provenance(self):
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "age": rng.integers(30, 80, size=60),
            "bmi": rng.normal(27.0, 4.0, size=60),
            "systolic_bp": rng.normal(130.0, 15.0, size=60),
            "cvd_risk": rng.integers(0, 2, size=60),
        })
        g1 = DifferentiallyPrivateSynthesizer(epsilon=2.0, delta=1e-5)
        g1.fit(df)
        s1 = g1.sample(25)

        g2 = DifferentiallyPrivateSynthesizer(epsilon=2.0, delta=1e-5)
        g2.fit(df)
        s2 = g2.sample(25)

        self.assertFalse(np.allclose(s1.values, s2.values))
        self.assertTrue(g1.audit_provenance.get("csprng_noise"))
        self.assertEqual(g1.audit_provenance.get("privacy_status"), "UNVERIFIED")
        self.assertIn("privacy_disclaimer", g1.audit_provenance)

    def test_hardcoded_demo_credentials_rejected(self):
        res = self.client.post(
            "/v1/auth/login",
            json={"account": "scientist@synthesizer.ai", "password": "ScientistPass2026!"},
        )
        self.assertEqual(res.status_code, 401)

    def test_register_and_login_roundtrip_with_signed_token(self):
        # Reset limiter state from prior intentional failed-login test
        limiter.request_history.clear()
        limiter.auth_backoff.clear()
        uid = uuid.uuid4().hex[:8]
        email = f"researcher_{uid}@example.org"
        username = f"res_{uid}"
        password = f"StrongPass!{uid}"

        reg = self.client.post(
            "/v1/auth/register",
            json={"username": username, "email": email, "password": password, "organization": "Open Lab"},
        )
        self.assertEqual(reg.status_code, 201)
        reg_data = reg.json()
        self.assertEqual(reg_data["status"], "REGISTERED")
        self.assertTrue(reg_data["token"].startswith("syn."))

        # Duplicate registration blocked
        dup = self.client.post(
            "/v1/auth/register",
            json={"username": username, "email": email, "password": password},
        )
        self.assertEqual(dup.status_code, 409)

        # Correct password succeeds with freshly signed token
        ok = self.client.post("/v1/auth/login", json={"account": email, "password": password})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["status"], "AUTHENTICATED")
        self.assertTrue(ok.json()["token"].startswith("syn."))

        # Wrong password rejected
        bad = self.client.post("/v1/auth/login", json={"account": email, "password": "WrongPassword99!"})
        self.assertEqual(bad.status_code, 401)

    def test_health_and_honest_runtime_no_fake_gpu(self):
        live = self.client.get("/health/live")
        self.assertEqual(live.status_code, 200)
        self.assertEqual(live.json()["status"], "LIVE")

        ready = self.client.get("/health/ready")
        self.assertEqual(ready.status_code, 200)
        self.assertIn(ready.json()["status"], ("READY", "DEGRADED"))

        health = self.client.get("/v1/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertFalse(body["gpu_available"])
        self.assertNotIn("A100", str(body))

        jobs = self.client.get("/v1/cluster/jobs")
        self.assertEqual(jobs.status_code, 200)
        self.assertEqual(jobs.json()["gpu_nodes_available"], 0)
        self.assertNotIn("CUDA A100", str(jobs.json()))

        spawn = self.client.post("/v1/cluster/action", json={"action": "spawn_node"})
        self.assertEqual(spawn.status_code, 501)

    def test_validate_and_report_never_claim_false_certification(self):
        val = self.client.post(
            "/v1/synth/validate",
            json={"generator_type": "dp_synth", "epsilon": 2.0, "n_samples": 100},
        )
        self.assertEqual(val.status_code, 200)
        vdata = val.json()
        self.assertFalse(vdata["dpdp_compliant"])
        self.assertFalse(vdata["formal_dp_verified"])
        self.assertEqual(vdata["privacy_status"], "EMPIRICAL_PRIVACY_TEST_ONLY")

        rep = self.client.get("/v1/ai-scientist/report?epsilon=2.0&generator_type=dp_synth")
        self.assertEqual(rep.status_code, 200)
        rdata = rep.json()
        self.assertEqual(rdata["privacy_status"], "UNVERIFIED")
        self.assertFalse(rdata["formal_dp_verified"])
        self.assertNotIn("96.0%", rdata["report"])
        self.assertNotIn("certified for multi-institutional", rdata["report"])

        cert = self.client.get("/v1/compliance/certificate?epsilon=2.0")
        self.assertEqual(cert.status_code, 200)
        self.assertEqual(cert.json()["privacy_status"], "UNVERIFIED")
        self.assertFalse(cert.json()["statutory_certification"])

    def test_ssrf_validation_and_research_query_unconfigured(self):
        for bad_url in (
            "file:///etc/passwd",
            "http://127.0.0.1:8080/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://localhost:9000/v1/health",
        ):
            with self.assertRaises(ValueError):
                validate_safe_url(bad_url, resolve_dns=False)

        old = os.environ.pop("SEARXNG_BASE_URL", None)
        try:
            res = self.client.post(
                "/v1/research/query",
                json={
                    "query": "DP-SGD vs Gaussian Copula for small clinical tables",
                    "include_urls": ["http://127.0.0.1/secret"],
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertFalse(data["search_performed"])
            self.assertEqual(data["citations"], [])
            self.assertEqual(len(data["blocked_urls"]), 1)
        finally:
            if old is not None:
                os.environ["SEARXNG_BASE_URL"] = old


if __name__ == "__main__":
    unittest.main()
