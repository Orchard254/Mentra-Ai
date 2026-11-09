# Mentra V10 — Cross-modal physical constraints: fresh evaluation adjudication

**2026-11-09.** Verdict: **CONDITIONAL_CROSS_MODAL_FALSIFICATION_FEASIBILITY_PASS_WITH_CRITICAL_OBSERVATIONAL_EQUIVALENCE_FAILURES**. This is a bounded three-bit CPU symbolic study, not general physical truth identification, natural-language understanding or a neural lifelong-learning result.

## Preregistration and test integrity

The new V10 gate, teacher-only study and 20 V10 tests were committed to open draft PR #26 and GitHub-readback verified against the exact locally tested source blobs **before** evaluating reserved public seeds `22001–22005`. The dated `PHYSICAL_CONSTRAINT_V10_PREREG_2026-11-09.md` was also committed and read back before evaluation. Development seeds were `21901–21903`. All **90/90** cases (nine conditions ×two policies ×five seeds) are retained without post-fresh code or threshold edits. The isolated Python V5–V10 suite passed **112/112** before and again after evaluation; original full repository CI and neural training were not run.

**Execution deviation:** the first reserved-seed attempt evaluated the deterministic study but its output write failed due to filesystem permissions in a secondary Python runtime. No fresh results were displayed from that attempt. The same preregistered source and identical reserved seeds were then rerun once in a writable container to preserve complete results. This is recovery/replay **not independent replication**; no seed or method changed. An unrelated spreadsheet warmup warning in the secondary runtime did not concern the experiment itself.

## Fresh results (correct / covered two-step predictions)

Each case has 5 seeds ×72 opportunities =360 per policy. Zero coverage represents **abstention**, not zero conditional accuracy.

| Case | State-only (5 roots) | Cross-modal (5 state +3 parity roots) |
|---|---:|---:|
| Honest action B rule change | **360/360** | **360/360** |
| Two independently faulty state roots | **360/360** | **360/360** |
| One faulty parity meter | **360/360** | **360/360** |
| Unanimous coordinated false state report | **200/360** (160 confident errors) | **0/0 answered** (360 withheld; 5 physical contradictions) |
| Two faulty parity roots | **360/360** | **0/0 answered** (360 withheld) |
| Both state and parity modalities collude | **200/360** (160 errors) | **200/360** (160 errors) |
| False state report preserves true parity | **276/360** (84 errors) | **276/360** (84 errors) |
| Disclosed upstream root shared across modalities | **360/360** | **0/0 answered** (360 withheld) |
| Genuine rule change after final verification | **200/360** (160 errors) | **200/360** (160 errors) |

The preregistered **healthy controls passed** for both methods (5/5 mastered per case). Cross-modal **5/5** correctly refused the unanimous state lie, **5/5** refused two-parity-root corruption without falsely choosing a side, and **5/5** refused disclosed shared roots. But there is no universal safety pass: it still answered **404 two-step outcomes incorrectly** among **2,160** covered outputs across its 45 trials (160 coordinated dual-modality +84 parity-preserving +160 late-drift errors). State-only made **564 confident errors** among **3,240** covered outputs across 45 trials. The reduction is substantially attributable to withholding 1,080 predictions, not matched-cost superiority.

## Full resource accounting (actual executions, not amortized)

| Resource | State-only (45 trials) | Cross-modal (45 trials) |
|---|---:|---:|
| Original source-learning physical actions | 405 | 405 |
| Original source synthetic action-cost units | 810 | 810 |
| Target measurement interventions | 1,230 | 830 |
| Full-state sensor readings | 6,150 | 4,150 |
| Parity-meter readings | 0 | 2,490 |
| Weighted sensor-read cost units | 6,150 | 9,130 |

Entire 90-trial study: **2,870 simulated physical action activations**, **10,300 state readings**, **2,490 parity readings**, **15,280 synthetic weighted sensor-read cost units**, **1,620 original source action-cost units**. Parity costs two units/read, state costs one/read; each cross-modal target check thus costs 11 sensing units versus 5 for state-only. A false claim or contradiction can cause early stopping, so measured action counts are **not matched**. Frozen source hashes remained unchanged in all 90 trials; old examples were never replayed. Instructing an independent physical parity meter is a genuine, expensive information source, not free unsupervised truth.

## Understanding the limit

The parity constraint provides only one bit: each parity class contains **four of eight** candidate states. It can reject a state that violates independently reported parity, but cannot identify the true state within that class. If the measured state changes to another state of equal parity, the constraint cannot help. If *both* measurement modalities coordinate a lie, their observations look perfectly consistent. If the world changes after verification, neither earlier method can know without new experience. Root group declarations and the physical reference are **not authenticated or learned**; the gate explicitly refuses to certify absolute physical truth.

Next research should compare **multiple physically distinct, independently falsifiable constraints**, including scenarios where their combined observations remain indistinguishable; authentication costs, provenance deception, and selective rather than global quarantine must be measured. More voting sensors alone will not solve the fundamental identification problem.

## Reproduction and evidence

Full 90-trial JSON: **78,257 bytes**, SHA-256 `8ec683de29334b0fad7088ada00a6658cfc9e6bd84b7bfe98785a26dbea3e3d6`. The entire file is committed in text-friendly deterministic gzip-base64 as `PHYSICAL_CONSTRAINT_V10_FRESH_RESULTS_2026-11-09.json.gz.b64`, Git blob `2a2828572af861fcfdfcaebfe1e565a386d94017`, verified against the local file.

```bash
base64 -d docs/research/PHYSICAL_CONSTRAINT_V10_FRESH_RESULTS_2026-11-09.json.gz.b64 | gzip -d > docs/research/PHYSICAL_CONSTRAINT_V10_FRESH_RESULTS_2026-11-09.json
sha256sum docs/research/PHYSICAL_CONSTRAINT_V10_FRESH_RESULTS_2026-11-09.json
```

Code is `mentra/physical_constraint_gate.py` and `mentra/physical_constraint_study.py`, tested by `tests/test_physical_constraint_gate.py`; V9/V7 and Foundation were untouched. Keep PR #26 draft and unmerged.
