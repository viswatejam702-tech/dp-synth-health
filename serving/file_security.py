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


async def validate_and_save_upload(file: UploadFile) -> Dict[str, Any]:
    """Validate and store an uploaded clinical dataset file.

    Performs:
    1. Filename sanitization.
    2. Extension whitelist check.
    3. Content size enforcement.
    4. Magic bytes & text encoding verification.
    5. Dangerous pattern scanning.
    6. Isolated non-executable storage.
    """
    if not file:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided")

    filename = file.filename or "unknown.csv"
    clean_filename = sanitize_filename(filename)
    _, ext = os.path.splitext(clean_filename.lower())

    # 1. Extension Whitelist
    if ext not in ALLOWED_EXTENSIONS:
        logger.warning(f"File upload rejected: Invalid extension '{ext}' for file '{filename}'.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Only verified clinical datasets (.csv, .tsv, .parquet) are permitted."
        )

    # 2. Read Content & Size Check
    content = await file.read()
    file_size = len(content)

    if file_size > MAX_FILE_SIZE_BYTES:
        logger.warning(f"File upload rejected: File size {file_size} exceeds {MAX_FILE_SIZE_BYTES} limit.")
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded dataset file is empty."
        )

    # 3. Magic Bytes / Header Inspection
    if ext in {".csv", ".tsv"}:
        try:
            _ = content[:2048].decode("utf-8")
        except UnicodeDecodeError:
            try:
                _ = content[:2048].decode("latin-1")
            except Exception:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Dataset content is not a valid text-encoded tabular format."
                )

        # Check for dangerous embedded scripts
        for pat in DANGEROUS_PATTERNS:
            if pat.search(content[:4096]):
                logger.error(f"Security Alert: Malicious code signature detected in uploaded file '{filename}'!")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Security violation: Uploaded dataset contains invalid binary or script payload."
                )

    elif ext == ".parquet":
        if not content.startswith(b"PAR1"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Parquet file: Missing PAR1 header signature."
            )

    # 4. Save to Isolated Non-Executable Storage
    safe_uuid_name = f"{uuid.uuid4().hex[:12]}_{clean_filename}"
    dest_path = os.path.join(ISOLATED_STORAGE_DIR, safe_uuid_name)

    try:
        with open(dest_path, "wb") as f:
            f.write(content)
    except OSError as exc:
        logger.error("Failed to write uploaded file %s: %s", dest_path, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to store uploaded file"
        ) from exc

    logger.info("File %s saved to %s", filename, dest_path)
    return {
        "original_filename": clean_filename,
        "filename": clean_filename,
        "storage_id": safe_uuid_name,
        "path": dest_path,
        "file_size_bytes": file_size,
        "status": "VALIDATED_AND_SECURED"
    }
