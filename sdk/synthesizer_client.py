"""
SYNTHESIZER-AI — Zero-Dependency Python SDK (`SynthesizerClient`).
Targets live FastAPI endpoints (`serving/server.py` / `api/index.py`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import httpx


class SynthesizerAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Synthesizer-AI HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class SynthesizerClient:
    def __init__(
        self,
        base_url: str = "http://localhost:9000",
        api_key: Optional[str] = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._timeout = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with httpx.Client(timeout=self._timeout) as client:
            r = client.request(method, f"{self.base_url}{path}", headers=self._headers(), json=body)
            if r.status_code >= 400:
                raise SynthesizerAPIError(r.status_code, r.text[:300])
            return r.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/v1/health")

    def list_experiments(self) -> Dict[str, Any]:
        return self._request("GET", "/v1/experiments")

    def run_synthetic_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request("POST", "/v1/generate", payload)
