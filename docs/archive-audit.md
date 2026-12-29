# Archive audit (Phase 02.1)
Run from repository root: `python scripts/audit_archives.py --archive-dir "D:\path\to\archives"`.
The script expects the official six ZIP filenames, recursively searches the supplied directory, computes SHA-256 fingerprints, checks ZIP CRCs, counts samples and compares image/mask IDs. It does not extract or modify archives. Fingerprints are local provenance, not verified publisher checksums. Image decoding, mask pixels and leakage checks are deferred. Report: `artifacts/data/archive_audit.json`. Tests use synthetic ZIPs, not actual images.
