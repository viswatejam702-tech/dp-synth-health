# SYNTHESIZER-AI — Security Audit (Phase 0)

- **Upload Hardening:** Commit `3f171ba` added validated file upload with magic-byte inspection.
- **Release Control Gap Identified:** No formal state machine enforcing `CREATED -> VALIDATION_PENDING -> PRIVACY_REVIEW -> UTILITY_REVIEW -> APPROVAL_REQUIRED -> APPROVED -> EXPORTED` with explicit DP-status labeling. Adding `compliance/release_governance.py`.
- **Legal/Compliance Honesty:** Technical DP/security controls do **not** constitute automatic HIPAA, GDPR, or India DPDP Act legal certification — always document human legal review requirements.
- **Never commit `.env` or `.env.local`.**
