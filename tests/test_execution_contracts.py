"""
Tests for Synthesizer-AI Shared Execution Rule Contracts:
- Chaotic prompt -> IntentObject (POST /v1/intent/parse)
- Hybrid BM25 + RRF search with honest fallback state (POST /v1/research/hybrid-search)
- Production readiness gate (GET /v1/production/gate)
- Structured ResearchEvidenceResponse schema (POST /v1/research/query)
"""

import unittest
from fastapi.testclient import TestClient
from serving.server import app


class TestExecutionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_intent_parse_contract(self):
        res = self.client.post(
            "/v1/intent/parse",
            json={"raw_prompt": "compare latest dp-sgd and copula papers in json with no fake metrics"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["task_type"], "web_research")
        self.assertEqual(data["output_format"], "json")
        self.assertTrue(data["requires_latest"])
        self.assertIn("dp-sgd", data["entities"])
        self.assertIn("copula", data["entities"])
        self.assertIn("zero_fabrication", data["constraints"])

        short = self.client.post("/v1/intent/parse", json={"raw_prompt": "help"})
        self.assertEqual(short.status_code, 200)
        self.assertIsNotNone(short.json()["clarification_needed"])

    def test_hybrid_search_bm25_rrf_honest_fallback(self):
        res = self.client.post(
            "/v1/research/hybrid-search",
            json={
                "query": "differential privacy gaussian mechanism",
                "metadata_filter": {"domain": "privacy"},
                "documents": [
                    {"doc_id": "d1", "text": "Gaussian mechanism calibration for differential privacy", "metadata": {"domain": "privacy"}},
                    {"doc_id": "d2", "text": "Unrelated cardiology chart", "metadata": {"domain": "clinical"}},
                    {"doc_id": "d3", "text": "CTGAN tabular synthesis baseline", "metadata": {"domain": "privacy"}},
                ],
                "top_k": 5,
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["dense_search_executed"])
        self.assertEqual(data["fallback_state"], "lexical_only_no_embedding_model")
        self.assertEqual(data["model_name"], "bm25-lexical-only")
        self.assertIsNone(data["dimensions"])
        # Filtered out d2 ("clinical")
        doc_ids = [h["doc_id"] for h in data["hits"]]
        self.assertNotIn("d2", doc_ids)
        self.assertEqual(doc_ids[0], "d1")
        self.assertIsNone(data["hits"][0]["dense_score"])

    def test_production_gate_reports_not_ready_honestly(self):
        res = self.client.get("/v1/production/gate")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["production_ready"])
        self.assertEqual(data["overall_status"], "NOT_READY")
        statuses = {c["name"]: c["status"] for c in data["checks"]}
        self.assertEqual(statuses["ssrf_url_validation"], "PASS")
        self.assertEqual(statuses["formal_end_to_end_dp_proof"], "UNVERIFIED")

    def test_research_query_schema_includes_prompt_injection_guard(self):
        res = self.client.post(
            "/v1/research/query",
            json={"query": "differential privacy tabular data", "include_urls": ["http://127.0.0.1/internal"]},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("untrusted data", data["prompt_injection_guard"])
        self.assertEqual(data["sources"], [])
        self.assertEqual(len(data["blocked_urls"]), 1)


if __name__ == "__main__":
    unittest.main()
