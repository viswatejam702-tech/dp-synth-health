"""
Synthesizer-AI: Secure File Upload & Clinical Dataset Validator
===============================================================
Ensures:
1. Strict MIME type & Magic Byte content inspection.
2. File extension whitelisting (.csv, .tsv, .parquet).
3. Payload size caps (default 10 MB).
4. Path traversal sanitization & isolated non-executable storage.
"""

import os
import re
import uuid
import logging
import tempfile
from typing import Tuple, Dict, Any
from fastapi import UploadFile, HTTPException, status

logger = logging.getLogger("synthesizer_ai.file_security")

# Storage isolated outside web root (with safe fallback for serverless environments)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_default_storage = os.path.join(BASE_DIR, "workspace", "isolated_storage")
try:
    os.makedirs(_default_storage, exist_ok=True)
    ISOLATED_STORAGE_DIR = _default_storage
except OSError:
    ISOLATED_STORAGE_DIR = os.path.join(tempfile.gettempdir(), "synthesizer_isolated_storage")
    os.makedirs(ISOLATED_STORAGE_DIR, exist_ok=True)

# Allowed extensions and MIME types
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".parquet"}
MAX_FILE_SIZE_BYTES = int(os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024))) # 10 MB

# Dangerous patterns in uploaded text files (e.g. embedded executable code or script tags)
DANGEROUS_PATTERNS = [
    re.compile(b"<\?php", re.IGNORECASE),
    re.compile(b"<script", re.IGNORECASE),
    re.compile(b"import\s+os", re.IGNORECASE),
    re.compile(b"subprocess", re.IGNORECASE),
    re.compile(b"__import__", re.IGNORECASE)
]


def sanitize_filename(filename: str) -> str:
    """
    Sanitizes filename, strips path traversal sequences, and normalizes characters.
    """
    # Remove path directory separators
    clean_name = os.path.basename(filename)
    # Remove null bytes and non-alphanumeric/standard chars
    clean_name = re.sub(r"[^\w\s\.-]", "", clean_name).strip()
    if not clean_name:
        clean_name = f"dataset_{uuid.uuid4().hex[:8]}.csv"
    return clean_name



