# E139 — Final Mentra research-stage experiment and build transition

**Status:** NOT QUALIFIED for integration. Research-only candidate for a provisional association memory. Close broad experiments after this.

Run from this directory:

```bash
python -m pip install numpy scikit-learn torch pytest
python e139.py --out . --e138-reference ./e138_reference
python safety_audit.py
python -m pytest -q test_e139.py test_known_safety_gaps.py
```

Input: synthetic co-observed same-event sentence forms about six toy directional relations. The E138 frozen checkpoints are provided under `e138_reference/`; no neural weights are trained in E139.

Read `PROTOCOL.md` (original), `SAFETY_AUDIT_PLAN.md` (post-primary), `REPORT.md` (full result), `RESEARCH_CONCLUSION.md` (E119–E139 synthesis), and `BUILD_PLAN.md` (next executable product phase). Raw evidence in `RESULTS.json`, `SAFETY_AUDIT.json`, and summaries. Four intentionally xfailed safety regression tests show why this prototype **must not** be merged as an understanding mechanism.