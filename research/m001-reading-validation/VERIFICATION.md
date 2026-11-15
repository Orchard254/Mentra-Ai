# M001-R0 verification and merge blockers

Date: 2026-11-15. Linux, CPU, Python/pytest, local isolated container. No network, paid services, hosted CI or neural training.

Executed:
- `PYTHONPATH=src pytest -q tests/test_memory.py tests/test_style_safety.py` → **8 passed**, exit 0.
- `PYTHONPATH=src python evidence/pilot.py` → 12 synthetic documents, 240 observations. Content-token coverage: initial four-word notes 21.10%; targeted reviewed five-word notes 30.95%; passive first-five 29.52%; random fifth word 27.79%; full-text source oracle 100%. These scores are *word retention*, not semantic correctness.
- Repeated full pilot run reproduced `RESULTS.json` byte-for-byte, SHA256 `4d494117d564fb68da5aab74f84b9e3171def273a5245a68d6d7998439c45a71`.
- Manual 12-sentence mixed negation/quotation/role-order safety packet preserved unverified observation source spans and left all generated links provisional.
- Local prototype ZIP created with 18 files; ZIP CRC intact and local SHA256 manifest verified.

**Not executed / merge blockers:** CLI test `tests/unit/test_reading_cli.py` was written but not executed inside the complete installed Mentra package. Private repository cannot be cloned from isolated runtime (DNS/network disabled), therefore the project's mandatory full `mentra doctor`, `pytest -q`, architecture layout tests, code lint and build are NOT verified. GitHub Actions credits unavailable. Keep this PR **DRAFT** pending these checks and independent review.

**No neural updates:** This is a deterministic reading notebook/SQLite system. It does not acquire semantic meaning or provide justified inferred facts. Accepted Academy checkpoint lineage and F1/F2 progression remain unchanged.
