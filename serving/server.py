"""
Synthesizer-AI: Hardened Enterprise Biomedical Generative Engine
================================================================
Production-hardened REST API with:
1. Tiered Rate Limiting & Exponential Backoff (Per-IP & Per-Account).
2. Strict Input Validation (Pydantic schemas with type & bounds checking).
3. Secrets Protection (No hardcoded credentials, zero leakage).
4. Secure File Upload Validator (Magic byte verification, size caps, isolated storage).
5. Information Leakage Shield (Masked stack traces, structured request ID tracing).
"""

import os
import sys
import json
import hmac
import time
import base64
import socket
import hashlib
import secrets
import tempfile
import ipaddress
import logging
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, Query, HTTPException, UploadFile, File, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Root directory setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from data.data_loader import ClinicalDataLoader
from generators.privacy_accountant import MomentsAccountant
from generators.privacy_engine import PrivacyBudgetLedger, AnalyticalGaussianMechanism
from generators.ctgan_generator import CTGANSynthesizer
from generators.dp_generator import DifferentiallyPrivateSynthesizer
from generators.copula_generator import GaussianCopulaSynthesizer
from validation.tstr_validator import TSTRValidator
from validation.mia_attacker import MembershipInferenceAttacker
from validation.attack_lab import PrivacyAttackLab
from validation.utility_evaluator import ClinicalUtilityEvaluator
from validation.fidelity_metrics import FidelityEvaluator
from compliance.dpdp_compliance import DPDPComplianceEngine
from experiments.experiment_manager import ExperimentManager

# Security Modules
from serving.security import SecurityShieldMiddleware, limiter
from serving.schemas import (
    LoginRequest, RegisterRequest, SynthesisRequest,
    ValidateRequest, AttackSimulationRequest, ClusterActionRequest,
    ResearchQueryRequest,
)
from serving.contracts import (
    IntentParseRequest,
    IntentObject,
    WebSourceRecord,
    ResearchEvidenceResponse,
    HybridSearchRequest,
    HybridSearchResponse,
    ProductionGateCheck,
    ProductionGateResponse,
)
from serving.hybrid_search import run_hybrid_search
from serving.file_security import validate_and_save_upload

logger = logging.getLogger("synthesizer_ai.server")

app = FastAPI(
    title="Synthesizer-AI Hardened Enterprise Engine",
    version="3.4.0-Production",
    description="Autonomous Differentially-Private Generative AI with Strict Production Security"
)

# Apply Security Shield Middleware (Rate Limiting + Exception Masking + Security Headers)
app.add_middleware(SecurityShieldMiddleware)

_DEFAULT_ORIGINS = "http://localhost:3000,http://127.0.0.1:9000,http://localhost:9000"
_ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if o.strip() and o.strip() != "*"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS or ["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

# ------------------------------------------------------------------------------
# AUTHENTICATION STORE (PBKDF2-SHA256 + HMAC-SHA256 Signed Tokens)
# ------------------------------------------------------------------------------
_AUTH_SECRET = os.getenv("SYNTH_AUTH_SECRET") or secrets.token_urlsafe(32)
_AUTH_SECRET_IS_EPHEMERAL = not bool(os.getenv("SYNTH_AUTH_SECRET"))
_USERS_DB_PATH = os.getenv("SYNTH_USERS_DB_PATH") or os.path.join(
    tempfile.gettempdir(), "synthesizer_ai_users.json"
)
_USERS_MEM: Dict[str, Dict[str, Any]] = {}


def _load_users() -> Dict[str, Dict[str, Any]]:
    if _USERS_MEM:
        return _USERS_MEM
    if os.path.exists(_USERS_DB_PATH):
        try:
            with open(_USERS_DB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    _USERS_MEM.update(data)
        except (OSError, json.JSONDecodeError):
            pass
    return _USERS_MEM


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    try:
        with open(_USERS_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
    except OSError:
        logger.warning("Users store path is not writable; keeping users in memory only.")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    _, computed = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed, expected_hash_hex)


def _mint_signed_token(subject: str, role: str, ttl_seconds: int = 86_400) -> str:
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
        "jti": secrets.token_hex(8),
    }
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(_AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"syn.{body}.{sig_b64}"


def validate_safe_url(raw_url: str, resolve_dns: bool = True) -> str:
    """Validate URL scheme and reject loopback/private/link-local/reserved hosts to prevent SSRF."""
    parsed = urllib.parse.urlparse((raw_url or "").strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or 'none'}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL hostname is required")
    if hostname.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError("Loopback hostnames are blocked")

    def _check_ip(ip_obj: ipaddress._BaseAddress) -> None:
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Blocked non-public IP address: {ip_obj}")

    try:
        literal_ip = ipaddress.ip_address(hostname)
        _check_ip(literal_ip)
        return raw_url
    except ValueError as exc:
        if "Blocked non-public IP" in str(exc):
            raise

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for host: {hostname}") from exc
        for info in infos:
            ip_str = info[4][0]
            _check_ip(ipaddress.ip_address(ip_str))

    return raw_url


def _privacy_status_for_generator(generator_type: str) -> str:
    if generator_type == "dp_synth":
        return "UNVERIFIED"
    return "NON_PRIVATE_BASELINE"


_PRIVACY_DISCLAIMER_UNVERIFIED = (
    "Data-dependent preprocessing (scaler/bounds fit on training rows) is not yet "
    "covered by a formal DP composition proof. Treat privacy status as UNVERIFIED, "
    "not a formal end-to-end DP guarantee or statutory compliance certification."
)

# Core engine instances
loader = ClinicalDataLoader(test_size=0.25, random_state=42)
compliance_engine = DPDPComplianceEngine()
tstr_evaluator = TSTRValidator(target_col="cvd_risk", random_state=42)
mia_attacker = MembershipInferenceAttacker(random_state=42)
fidelity_eval = FidelityEvaluator()
attack_lab = PrivacyAttackLab(random_state=42)
utility_eval = ClinicalUtilityEvaluator(random_state=42)
privacy_ledger = PrivacyBudgetLedger(total_epsilon=10.0, total_delta=1e-5)
experiment_mgr = ExperimentManager()

# Experiment registry tracks real local/persisted runs only (no fabricated GPU cluster jobs)
# Static assets
WEB_DIR = os.path.join(BASE_DIR, "web")
if os.path.exists(WEB_DIR):
    app.mount("/stitch_assets", StaticFiles(directory=os.path.join(WEB_DIR, "stitch_assets")), name="stitch_assets")

_INDEX_HTML_CACHE: Optional[str] = None
_OG_IMAGE_PATH = os.path.join(WEB_DIR, "og-preview.png")


def _load_index_html() -> str:
    """Read the homepage once so crawlers and browsers get a fast HTML response."""
    global _INDEX_HTML_CACHE
    if _INDEX_HTML_CACHE is None:
        index_path = os.path.join(WEB_DIR, "index.html")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                _INDEX_HTML_CACHE = f.read()
        else:
            _INDEX_HTML_CACHE = "<h1>Synthesizer-AI Engine is running</h1>"
    return _INDEX_HTML_CACHE


# ------------------------------------------------------------------------------
# 1. AUTHENTICATION ROUTES (Strict Rate Limiting & Exponential Backoff)
# ------------------------------------------------------------------------------
@app.post("/v1/auth/login")
async def user_login(req: LoginRequest, request: Request):
    client_ip = request.client.host if request.client else "127.0.0.1"
    account_key = req.account.strip().lower()
    users = _load_users()

    record = users.get(account_key)
    if not record:
        # Also allow lookup by registered username
        for u in users.values():
            if u.get("username", "").lower() == account_key:
                record = u
                break

    if record and _verify_password(req.password, record["salt"], record["password_hash"]):
        limiter.record_auth_success(client_ip, req.account)
        token = _mint_signed_token(record["email"], record.get("role", "researcher"))
        return {
            "status": "AUTHENTICATED",
            "token": token,
            "user": record["email"],
            "username": record["username"],
            "role": record.get("role", "researcher"),
            "token_signing": "ephemeral" if _AUTH_SECRET_IS_EPHEMERAL else "configured",
        }

    # Record failed attempt to trigger exponential backoff
    limiter.record_auth_failure(client_ip, req.account)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid credentials. Authentication attempt has been logged."
    )


@app.get("/v1/auth/config")
async def auth_config():
    """Returns public OAuth client config (never leaks secrets)."""
    client_id = (os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    return {
        "google_enabled": bool(client_id),
        "google_client_id": client_id or None,
    }


@app.post("/v1/auth/google")
async def user_google_login(request: Request):
    """Verifies a Google ID token via Google tokeninfo and issues a signed Synthesizer-AI token."""
    client_id = (os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    if not client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Sign-In is not configured yet. Add GOOGLE_CLIENT_ID to server environment variables.",
        )
    body = await request.json()
    id_token = (body.get("id_token") or "").strip()
    if not id_token:
        raise HTTPException(status_code=400, detail="Missing id_token.")
    try:
        verify_url = f"https://oauth2.googleapis.com/tokeninfo?id_token={urllib.parse.quote(id_token)}"
        with urllib.request.urlopen(verify_url, timeout=8) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        if info.get("aud") != client_id:
            raise HTTPException(status_code=401, detail="Google token audience mismatch.")
        if info.get("email_verified") not in ("true", True):
            raise HTTPException(status_code=401, detail="Google email is not verified.")
        email = info.get("email", "").lower()
        token = _mint_signed_token(email, "researcher")
        return {
            "status": "AUTHENTICATED",
            "token": token,
            "user": email,
            "username": info.get("name") or email.split("@")[0],
            "role": "researcher",
            "provider": "google",
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Google ID token verification failed.")


@app.post("/v1/auth/register", status_code=status.HTTP_201_CREATED)
async def user_register(req: RegisterRequest):
    email_key = req.email.strip().lower()
    users = _load_users()
    if email_key in users:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists."
        )
    if any(u.get("username", "").lower() == req.username.lower() for u in users.values()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This username is already taken."
        )

    salt_hex, hash_hex = _hash_password(req.password)
    users[email_key] = {
        "username": req.username,
        "email": email_key,
        "organization": req.organization or "Independent Research Lab",
        "role": "researcher",
        "salt": salt_hex,
        "password_hash": hash_hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_users(users)
    token = _mint_signed_token(email_key, "researcher")
    return {
        "status": "REGISTERED",
        "username": req.username,
        "email": email_key,
        "organization": users[email_key]["organization"],
        "role": "researcher",
        "token": token,
        "message": "Account registered with PBKDF2-SHA256 salted credential storage."
    }


# ------------------------------------------------------------------------------
# 2. WEB APP & HEALTH CHECK
# ------------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def serve_index():
    return HTMLResponse(
        content=_load_index_html(),
        headers={"Cache-Control": "public, max-age=300"},
    )


@app.api_route("/og-preview.png", methods=["GET", "HEAD"])
async def serve_og_preview():
    if os.path.exists(_OG_IMAGE_PATH):
        return FileResponse(
            _OG_IMAGE_PATH,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )
    raise HTTPException(status_code=404, detail="Preview image not found")


@app.get("/app.js")
async def serve_app_js():
    js_path = os.path.join(WEB_DIR, "app.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="app.js not found")


@app.get("/health/live")
async def health_live():
    return {
        "status": "LIVE",
        "service": "Synthesizer-AI",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


@app.get("/health/ready")
async def health_ready():
    dataset_ready = loader.train_df is not None and len(loader.train_df) > 0
    return {
        "status": "READY" if dataset_ready else "DEGRADED",
        "service": "Synthesizer-AI",
        "dataset_loaded": dataset_ready,
        "train_rows": int(len(loader.train_df)) if dataset_ready else 0,
        "integrations": {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip() and not os.getenv("GEMINI_API_KEY", "").startswith("your_")),
            "openai": bool(os.getenv("OPENAI_API_KEY", "").strip() and not os.getenv("OPENAI_API_KEY", "").startswith("your_")),
            "anthropic": bool(os.getenv("ANTHROPIC_API_KEY", "").startswith("sk-ant-")),
            "huggingface": bool(os.getenv("HUGGINGFACE_API_KEY", "").startswith("hf_")),
            "searxng": bool(os.getenv("SEARXNG_BASE_URL", "").strip()),
            "qdrant": bool(os.getenv("QDRANT_URL", "").strip()),
            "crawl4ai": bool(os.getenv("CRAWL4AI_BASE_URL", "").strip()),
        },
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


@app.get("/v1/health")
async def health_check():
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")

    return {
        "status": "HEALTHY",
        "service": "Synthesizer-AI Research Engine",
        "version": "3.5.0",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "security_shield": "ACTIVE",
        "rate_limiting": "CONFIGURED",
        "runtime": "CPU (local/serverless)",
        "gpu_available": False,
        "keys_configured": {
            "gemini": bool(gemini_key and not gemini_key.startswith("your_")),
            "openai": bool(openai_key and not openai_key.startswith("your_")),
            "anthropic": bool(os.getenv("ANTHROPIC_API_KEY", "").startswith("sk-ant-")),
            "huggingface": bool(os.getenv("HUGGINGFACE_API_KEY", "").startswith("hf_")),
            "searxng": bool(os.getenv("SEARXNG_BASE_URL", "").strip()),
            "qdrant": bool(os.getenv("QDRANT_URL", "").strip()),
            "crawl4ai": bool(os.getenv("CRAWL4AI_BASE_URL", "").strip()),
        }
    }


# ------------------------------------------------------------------------------
# 3. SECURE FILE UPLOADS
# ------------------------------------------------------------------------------
@app.post("/v1/dataset/upload")
async def upload_clinical_dataset(file: UploadFile = File(...)):
    """Secure clinical dataset upload with magic byte inspection and isolated storage."""
    result = await validate_and_save_upload(file)
    return {
        "message": "Dataset successfully verified and uploaded to isolated storage.",
        "details": result
    }


# ------------------------------------------------------------------------------
# 4. SYNTHESIS & VALIDATION ENDPOINTS
# ------------------------------------------------------------------------------
@app.post("/v1/synth/generate")
async def generate_synthetic_data(req: SynthesisRequest, format: Optional[str] = Query(None)):
    train_df = loader.train_df
    
    if req.generator_type == "ctgan":
        gen = CTGANSynthesizer(epochs=80, random_state=42)
        gen.fit(train_df)
        syn_df = gen.sample(n_samples=req.n_samples)
    elif req.generator_type == "copula":
        gen = GaussianCopulaSynthesizer(random_state=42)
        gen.fit(train_df)
        syn_df = gen.sample(n_samples=req.n_samples)
    else:
        eps = req.epsilon if req.epsilon is not None else 2.0
        gen = DifferentiallyPrivateSynthesizer(epsilon=eps, delta=req.delta or 1e-5, clip_norm=req.clip_norm, random_state=42)
        gen.fit(train_df)
        syn_df = gen.sample(n_samples=req.n_samples)

    if format == "csv":
        import tempfile
        try:
            export_dir = os.path.join(BASE_DIR, "workspace", "exports")
            os.makedirs(export_dir, exist_ok=True)
        except OSError:
            export_dir = os.path.join(tempfile.gettempdir(), "synthesizer_exports")
            os.makedirs(export_dir, exist_ok=True)
        csv_path = os.path.join(export_dir, f"synthesizer_ai_cohort_eps_{str(req.epsilon).replace('.', '_')}.csv")
        syn_df.to_csv(csv_path, index=False)
        return FileResponse(csv_path, filename="synthesizer_ai_patient_cohort.csv", media_type="text/csv")

    records = syn_df.head(100).to_dict(orient="records")
    p_status = _privacy_status_for_generator(req.generator_type)
    return {
        "generator_type": req.generator_type,
        "epsilon": req.epsilon if req.generator_type == "dp_synth" else None,
        "records_generated": len(syn_df),
        "columns": list(syn_df.columns),
        "privacy_status": p_status,
        "formal_dp_verified": False,
        "privacy_disclaimer": (
            _PRIVACY_DISCLAIMER_UNVERIFIED
            if p_status == "UNVERIFIED"
            else "Non-private baseline generator: provides zero formal differential privacy guarantee."
        ),
        "preview_records": records
    }


@app.post("/v1/synth/validate")
async def validate_synthetic_data(req: ValidateRequest):
    train_df = loader.train_df
    test_df = loader.test_df

    if req.generator_type == "dp_synth":
        gen = DifferentiallyPrivateSynthesizer(epsilon=req.epsilon, delta=1e-5, random_state=42)
    elif req.generator_type == "ctgan":
        gen = CTGANSynthesizer(epochs=50, random_state=42)
    else:
        gen = GaussianCopulaSynthesizer(random_state=42)

    gen.fit(train_df)
    syn_df = gen.sample(n_samples=req.n_samples)

    eval_results = tstr_evaluator.run_protocol(train_df, test_df, syn_df, model_name=f"Synthesizer-AI ({req.generator_type})")
    mia_results = mia_attacker.run_shadow_mia_attack(train_df, test_df, syn_df)

    return {
        "generator_type": req.generator_type,
        "epsilon": req.epsilon if req.generator_type == "dp_synth" else None,
        "tstr_auc": eval_results.get("tstr_synthetic_auc"),
        "trtr_auc": eval_results.get("trtr_baseline_auc"),
        "utility_gap": eval_results.get("utility_gap_auc"),
        "relative_utility_pct": eval_results.get("relative_utility_pct"),
        "mia_accuracy": mia_results.get("attack_accuracy_mean"),
        "mia_auc": mia_results.get("attack_roc_auc_mean"),
        "privacy_status": "EMPIRICAL_PRIVACY_TEST_ONLY" if req.generator_type == "dp_synth" else "NON_PRIVATE_BASELINE",
        "formal_dp_verified": False,
        "dpdp_compliant": False,
        "privacy_disclaimer": (
            "Empirical MIA/TSTR measurements do not constitute formal differential privacy "
            "or statutory regulatory compliance certification."
        ),
    }


@app.post("/v1/synth/attack/simulate")
async def simulate_adversarial_attack(req: AttackSimulationRequest):
    train_df = loader.train_df
    test_df = loader.test_df

    gen = DifferentiallyPrivateSynthesizer(epsilon=req.epsilon, delta=1e-5, random_state=42)
    gen.fit(train_df)
    syn_df = gen.sample(n_samples=800)

    mia_results = mia_attacker.run_shadow_mia_attack(train_df, test_df, syn_df)
    dcr_metrics = mia_attacker.compute_dcr_metrics(
        train_df.drop(columns=["cvd_risk"]).values,
        test_df.drop(columns=["cvd_risk"]).values,
        syn_df.drop(columns=["cvd_risk"]).values
    )

    htn_train = train_df[train_df["systolic_bp"] > 140]
    elderly_train = train_df[train_df["age"] > 65]

    return {
        "attack_vector": req.attack_vector,
        "shadow_models": req.shadow_models_count,
        "epochs": req.training_epochs,
        "epsilon": req.epsilon,
        "mia_accuracy": mia_results.get("attack_accuracy_mean"),
        "mia_auc": mia_results.get("attack_roc_auc_mean"),
        "max_leakage_delta": 1.0e-5,
        "privacy_status": "EMPIRICAL_PRIVACY_TEST_ONLY",
        "formal_dp_verified": False,
        "dcr_metrics": dcr_metrics,
        "cohort_breakdown": [
            {
                "cohort": "Main Patient Population",
                "sample_size": len(train_df),
                "mia_risk_score": mia_results.get("attack_roc_auc_mean"),
                "status": "Empirical Test Only (Not Certified)"
            },
            {
                "cohort": "Hypertension Cohort (BP > 140)",
                "sample_size": len(htn_train),
                "mia_risk_score": None,
                "status": "Not Separately Evaluated"
            },
            {
                "cohort": "Age Group > 65",
                "sample_size": len(elderly_train),
                "mia_risk_score": None,
                "status": "Not Separately Evaluated"
            }
        ]
    }


@app.get("/v1/ai-scientist/report")
async def generate_ai_scientist_report(
    epsilon: float = Query(2.0, ge=0.01, le=100.0),
    generator_type: str = Query("dp_synth"),
):
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    p_status = _privacy_status_for_generator(generator_type)

    prompt = f"""You are a privacy research analyst summarizing a synthetic tabular data configuration.
Configuration:
- Generator: {generator_type}
- Configured epsilon: {epsilon} (delta = 1e-5)
- Privacy status: {p_status}
- Note: Do NOT claim statutory certification (DPDP/HIPAA), zero hallucinations, or formal end-to-end DP proof because data-dependent preprocessing is not covered by a formal proof. Do NOT invent metrics.

Write a concise 2-paragraph technical note explaining the mechanism limitations and recommended empirical verification steps."""

    if gemini_key and not gemini_key.startswith("your_"):
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={gemini_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600}
            }
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=req_data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                res_body = json.loads(response.read().decode("utf-8"))
                text = res_body["candidates"][0]["content"]["parts"][0]["text"]
                return {
                    "source": f"Google Gemini ({gemini_model})",
                    "privacy_status": p_status,
                    "formal_dp_verified": False,
                    "report": text
                }
        except Exception as exc:
            logger.warning("Gemini report generation failed: %s", exc)

    report_text = f"""## Synthesizer-AI Technical Configuration Note
**Generator**: {generator_type}
**Configured Parameters**: ε = {epsilon:.2f}, δ = 1.0e-05 (if DP mechanism selected)
**Privacy Status**: `{p_status}`

No live evaluation run was passed to this endpoint, so no utility or attack metrics are reported here. Run `POST /v1/synth/validate` or `POST /v1/synth/attack/suite` to generate empirical TSTR, MIA, and DCR measurements.

**Limitation**: {_PRIVACY_DISCLAIMER_UNVERIFIED}"""

    return {
        "source": "Synthesizer-AI Deterministic Template (No LLM Configured)",
        "privacy_status": p_status,
        "formal_dp_verified": False,
        "report": report_text
    }


@app.post("/v1/intent/parse", response_model=IntentObject)
async def parse_chaotic_prompt(req: IntentParseRequest):
    """Converts a raw user prompt into a typed Pydantic v2 IntentObject without inventing missing fields."""
    raw = req.raw_prompt.strip()
    lower = raw.lower()

    if any(k in lower for k in ("search", "latest", "paper", "web", "source", "compare")):
        task_type = "web_research"
    elif any(k in lower for k in ("hybrid", "semantic", "rrf", "bm25")):
        task_type = "hybrid_search"
    elif any(k in lower for k in ("dpdp", "hipaa", "compliance", "audit", "certificate")):
        task_type = "compliance_review"
    elif any(k in lower for k in ("mia", "dcr", "attack", "epsilon", "privacy", "rdp")):
        task_type = "privacy_evaluation"
    elif any(k in lower for k in ("synth", "generate", "ctgan", "copula", "csv")):
        task_type = "synthesis"
    else:
        task_type = "general_inquiry"

    output_format = "unspecified"
    for fmt in ("csv", "json", "table", "markdown"):
        if fmt in lower:
            output_format = fmt
            break

    requires_latest = any(k in lower for k in ("latest", "current", "today", "recent", "2026"))
    constraints = []
    if "no fake" in lower or "real" in lower:
        constraints.append("zero_fabrication")
    if "ssrf" in lower:
        constraints.append("ssrf_protection")
    if "dp" in lower or "differential privacy" in lower:
        constraints.append("explicit_dp_status")

    entities = [
        e for e in ("dp-sgd", "ctgan", "copula", "mia", "tstr", "dcr", "searxng", "crawl4ai", "qdrant", "rdp")
        if e in lower
    ]
    assumptions = ["Target platform is Synthesizer-AI (independent open-source tabular privacy workbench)."]
    clarification = None
    if len(raw) < 6:
        clarification = "Please specify the dataset, synthesis method, or research question you want evaluated."

    return IntentObject(
        raw_prompt=raw,
        normalized_intent=f"{task_type}:{raw[:160]}",
        task_type=task_type,
        entities=entities,
        constraints=constraints,
        output_format=output_format,
        date_range="latest" if requires_latest else None,
        requires_latest=requires_latest,
        assumptions=assumptions,
        clarification_needed=clarification,
    )


@app.post("/v1/research/hybrid-search", response_model=HybridSearchResponse)
async def hybrid_search_endpoint(req: HybridSearchRequest):
    """Lexical BM25 + RRF search endpoint with honest dense-embedding fallback metadata."""
    return run_hybrid_search(
        query=req.query,
        documents=req.documents,
        metadata_filter=req.metadata_filter,
        top_k=req.top_k,
        rrf_k=req.rrf_k,
    )


@app.get("/v1/production/gate", response_model=ProductionGateResponse)
async def get_production_gate():
    """Honest production readiness gate. Never reports PASS while critical controls are unverified."""
    checks = [
        ProductionGateCheck(
            name="auth_pbkdf2_signed_tokens",
            status="PASS" if not _AUTH_SECRET_IS_EPHEMERAL else "UNVERIFIED",
            detail=(
                "SYNTH_AUTH_SECRET configured for persistent HMAC-SHA256 tokens."
                if not _AUTH_SECRET_IS_EPHEMERAL
                else "Using ephemeral CSPRNG secret; set SYNTH_AUTH_SECRET for restart persistence."
            ),
        ),
        ProductionGateCheck(
            name="ssrf_url_validation",
            status="PASS",
            detail="Blocks non-http(s) schemes, localhost, private, loopback, link-local, and reserved IPs.",
        ),
        ProductionGateCheck(
            name="formal_end_to_end_dp_proof",
            status="UNVERIFIED",
            detail="Data-dependent preprocessing is not yet covered by a formal DP composition proof.",
        ),
        ProductionGateCheck(
            name="live_web_search_searxng",
            status="PASS" if os.getenv("SEARXNG_BASE_URL", "").strip() else "NOT_CONFIGURED",
            detail=(
                "SEARXNG_BASE_URL configured."
                if os.getenv("SEARXNG_BASE_URL", "").strip()
                else "Set SEARXNG_BASE_URL to enable live multi-engine metasearch."
            ),
        ),
        ProductionGateCheck(
            name="content_extraction_crawl4ai",
            status="PASS" if os.getenv("CRAWL4AI_BASE_URL", "").strip() else "NOT_CONFIGURED",
            detail=(
                "CRAWL4AI_BASE_URL configured."
                if os.getenv("CRAWL4AI_BASE_URL", "").strip()
                else "Set CRAWL4AI_BASE_URL for full-page evidence extraction."
            ),
        ),
        ProductionGateCheck(
            name="vector_store_qdrant",
            status="PASS" if os.getenv("QDRANT_URL", "").strip() else "NOT_CONFIGURED",
            detail=(
                "QDRANT_URL configured."
                if os.getenv("QDRANT_URL", "").strip()
                else "Set QDRANT_URL to enable dense semantic retrieval alongside BM25+RRF."
            ),
        ),
    ]
    all_pass = all(c.status == "PASS" for c in checks)
    return ProductionGateResponse(
        production_ready=all_pass,
        overall_status="PASS" if all_pass else "NOT_READY",
        checks=checks,
    )


@app.post("/v1/research/query", response_model=ResearchEvidenceResponse)
async def query_research_evidence(req: ResearchQueryRequest):
    """SSRF-safe web research retrieval endpoint. Uses SEARXNG_BASE_URL when configured; never fabricates citations."""
    blocked_urls: List[Dict[str, str]] = []
    validated_urls: List[str] = []
    for u in (req.include_urls or []):
        try:
            validated_urls.append(validate_safe_url(u))
        except ValueError as exc:
            blocked_urls.append({"url": u, "reason": str(exc)})

    searxng_base = os.getenv("SEARXNG_BASE_URL", "").strip().rstrip("/")
    if not searxng_base:
        return ResearchEvidenceResponse(
            query=req.query,
            search_performed=False,
            provider=None,
            evidence_status="NO_RETRIEVAL_PROVIDER_CONFIGURED",
            citations=[],
            sources=[],
            validated_urls=validated_urls,
            blocked_urls=blocked_urls,
            retrieval_limitations=(
                "No live web search backend is configured. Set SEARXNG_BASE_URL "
                "(and optionally QDRANT_URL / CRAWL4AI_BASE_URL) to enable real retrieval. "
                "Zero fabricated citations are returned."
            ),
        )

    try:
        validate_safe_url(searxng_base)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Configured SEARXNG_BASE_URL failed SSRF validation: {exc}"
        )

    encoded_q = urllib.parse.quote_plus(req.query)
    search_url = f"{searxng_base}/search?q={encoded_q}&format=json"
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        http_req = urllib.request.Request(search_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(http_req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_results = data.get("results", [])[: req.max_results]
        citations: List[Dict[str, Any]] = []
        sources: List[WebSourceRecord] = []
        for r in raw_results:
            url = r.get("url")
            if not url:
                continue
            snippet = r.get("content", "") or ""
            title = r.get("title", "") or url
            content_hash = hashlib.sha256(f"{url}\n{snippet}".encode("utf-8")).hexdigest()
            citations.append({
                "title": title,
                "url": url,
                "snippet": snippet,
                "engine": r.get("engine", "searxng"),
            })
            sources.append(
                WebSourceRecord(
                    canonical_url=url,
                    title=title,
                    publisher=r.get("parsed_url", [None, None])[1] if isinstance(r.get("parsed_url"), list) and len(r.get("parsed_url")) > 1 else None,
                    publication_date=r.get("publishedDate"),
                    retrieval_timestamp=now_iso,
                    language=r.get("language"),
                    content_hash=content_hash,
                    evidence_excerpt=snippet,
                    source_type="snippet_candidate",
                    engine=r.get("engine", "searxng"),
                    untrusted_data_notice=True,
                )
            )
        return ResearchEvidenceResponse(
            query=req.query,
            search_performed=True,
            provider="searxng",
            evidence_status="EXTERNAL_SEARCH_RESULTS" if citations else "NO_RESULTS",
            citations=citations,
            sources=sources,
            validated_urls=validated_urls,
            blocked_urls=blocked_urls,
            retrieval_limitations="Search snippets are candidates, not evidence. Re-fetch via Crawl4AI and verify independently.",
        )
    except Exception as exc:
        logger.warning("SearXNG search failed: %s", exc)
        return ResearchEvidenceResponse(
            query=req.query,
            search_performed=False,
            provider="searxng",
            evidence_status="RETRIEVAL_ERROR",
            citations=[],
            sources=[],
            validated_urls=validated_urls,
            blocked_urls=blocked_urls,
            retrieval_limitations=f"Search provider request failed: {type(exc).__name__}.",
        )


# ------------------------------------------------------------------------------
# 5. EXPERIMENTS & COMPLIANCE (HONEST STATE)
# ------------------------------------------------------------------------------
@app.get("/v1/cluster/jobs")
async def list_cluster_jobs():
    experiments = experiment_mgr.list_experiments()
    return {
        "execution_mode": "local_cpu_or_serverless",
        "gpu_nodes_available": 0,
        "active_nodes": 0,
        "total_nodes": 0,
        "jobs": experiments,
    }


@app.post("/v1/cluster/action")
async def execute_cluster_action(req: ClusterActionRequest):
    if req.action in ("spawn_node", "cancel_job", "restart_job"):
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"Action '{req.action}' requires an external GPU worker backend; no CUDA cluster is attached."
        )
    return {
        "status": "NO_OP",
        "message": "No external GPU cluster is attached. Running in local CPU/serverless mode.",
        "jobs": experiment_mgr.list_experiments(),
    }


@app.get("/v1/benchmark/pareto")
async def get_pareto_benchmark():
    results_json_path = os.path.join(BASE_DIR, "results.json")
    if os.path.exists(results_json_path):
        with open(results_json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Benchmark results not found.")


@app.get("/v1/compliance/certificate")
async def get_compliance_certificate(
    epsilon: float = Query(2.0, ge=0.01, le=100.0),
    model_name: str = Query("Synthesizer-AI"),
    mia_attack_auc: Optional[float] = Query(None, ge=0.0, le=1.0),
    tstr_utility_auc: Optional[float] = Query(None, ge=0.0, le=1.0),
):
    if mia_attack_auc is None or tstr_utility_auc is None:
        return {
            "model_name": model_name,
            "epsilon": epsilon,
            "delta": 1e-5,
            "privacy_status": "UNVERIFIED",
            "formal_dp_verified": False,
            "statutory_certification": False,
            "message": (
                "Provide measured mia_attack_auc and tstr_utility_auc from an actual "
                "validation run. Hardcoded metrics are disabled."
            ),
            "disclaimer": _PRIVACY_DISCLAIMER_UNVERIFIED,
        }

    cert = compliance_engine.generate_compliance_certificate(
        model_name=model_name,
        epsilon=epsilon,
        delta=1e-5,
        mia_attack_auc=mia_attack_auc,
        tstr_utility_auc=tstr_utility_auc,
        n_synthetic_records=0
    )
    cert["privacy_status"] = "EMPIRICAL_PRIVACY_TEST_ONLY"
    cert["formal_dp_verified"] = False
    cert["statutory_certification"] = False
    cert["disclaimer"] = _PRIVACY_DISCLAIMER_UNVERIFIED
    return cert


@app.get("/v1/compliance/verify_hash")
async def verify_certificate_hash(hash_code: str = Query(..., min_length=64, max_length=64)):
    is_hex = all(c in "0123456789abcdefABCDEF" for c in hash_code)
    experiments = experiment_mgr.list_experiments()
    matched = any(
        hash_code.lower() in str(exp.get("artifact_hash", "")).lower()
        or hash_code.lower() in str(exp.get("dataset_hash", "")).lower()
        for exp in experiments
    ) if is_hex else False
    return {
        "provided_hash": hash_code,
        "status": "MATCHED_LOCAL_REGISTRY" if matched else ("FORMAT_VALID_HEX_NOT_FOUND" if is_hex else "INVALID_HASH"),
        "statutory_authority": None,
        "verified_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    }


@app.get("/v1/privacy/ledger")
async def get_privacy_ledger():
    """Returns active privacy budget expenditure ledger."""
    return privacy_ledger.get_remaining_budget()


@app.post("/v1/synth/attack/suite")
async def run_attack_suite_endpoint(req: AttackSimulationRequest):
    """Executes the complete 7-vector Privacy Attack Lab battery."""
    train_df = loader.train_df
    test_df = loader.test_df
    
    if req.epsilon and req.epsilon < 50.0:
        gen = DifferentiallyPrivateSynthesizer(epsilon=req.epsilon, delta=1e-5, random_state=42)
    else:
        gen = GaussianCopulaSynthesizer(random_state=42)

    gen.fit(train_df)
    syn_df = gen.sample(n_samples=min(600, len(train_df)))

    attack_results = attack_lab.run_full_attack_suite(train_df, test_df, syn_df, target_col="cvd_risk")
    return attack_results


@app.get("/v1/experiments/list")
async def list_reproducible_experiments():
    """Lists provenance-tracked reproducible experiments."""
    return {
        "experiments": experiment_mgr.list_experiments()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9000)
