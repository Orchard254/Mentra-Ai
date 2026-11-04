# Mentra V0.13 — Rehearsal starvation and per-role retention audit

**Outcome: CONFIRMED SCHEDULER BUG; CORRECTED SCHEDULER IMPLEMENTED; NO CHECKPOINT PROMOTION.** Mentra V0.3 remains the official student. V0.13 is an engineering/research diagnostic, **not an independent generalization experiment**. No GPU, teacher API, new trained weights, or full historical backup were needed.

## 1. Source defect

V0.10 and V0.12 selected old-skill replay labels using an index of the form `(step + slot) % n_skills`, where `slot=(step-1)%20`. Therefore `step + slot` is **always odd**, so the two-skill QA and grammar rehearsal selected **only `action`**, never `who`. The four-skill order rehearsal selected only some last-position roles.

Exact coverage reconstructed from the original programs:

| Rehearsal, V0.12 (400 steps) | Old bug | Corrected schedule |
|---|---:|---:|
| QA `who` / `action` | **0 / 40** | **20 / 20** |
| Grammar `who` / `action` | **0 / 40** | **20 / 20** |
| Prior order `first_who` / `last_who` | **0 / 20** | **10 / 10** |
| Prior order `first_action` / `last_action` | **0 / 20** | **10 / 10** |

V0.10 (600 steps) had the same QA/grammar starvation (0/60 each for `who`) and no first-position order rehearsal. This is an observed code-level defect and **a plausible cause** of past forgetting, not proof it caused every regression.

## 2. Implemented repair and reproduction

Added `mentra/rehearsal_policy.py` with two policies:
- **`legacy`** reproduces the historical formula *exactly*, to keep previous V0.12 experiments reproducible.
- **`balanced`** selects all QA and grammar labels every cycle and rotates every prior-order label across cycles, with equal frequencies over the experiment's length.

`mentra.transfer_curriculum.train_arm` now accepts optional `replay_policy="legacy"`. The default retains historical behavior; only the independent V0.13 study opts into `balanced`. Existing training datasets, previous checkpoints and old reports are not rewritten. The `role_regression_failures` helper adds a role-level check for future experiments without retroactively changing the original V0.12 checkpoint decisions.

## 3. Protocol (frozen before pilot)

`BENCHMARK_V0.13_DIAGNOSTIC_PROTOCOL.json` was committed to GitHub in `research/v0.13-rehearsal-coverage-audit` at **`70abacd38c6aa898cacec6f8e79dc2ba48f04a5d`** before any V0.13 training. Starting weights were SHA-256 checked:

- Seed 1212: V0.10 contrastive seed 1012, `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- Seed 1213: V0.10 contrastive seed 1013, `aa97de83435a275d63343a7e83bfe35e91700a13be344a0da1090d27efd9c080`.

Both policies use **exactly 160 training updates per seed**, batch 16, LR 0.00012, V0.12 *training-only* synthetic data, the same format-diverse curriculum, optimizer, initialization and random seed. The **only experimental treatment** is which old-skill label gets rehearsed at preassigned replay steps; counts per category and sampling schedule remain unchanged. Results use previously exposed V0.12 validation and old-skill validation for debugging. **No V0.12 final test was consulted** and no new final test was performed. This cannot support fresh generalization claims.

Main machine report: `reports/rehearsal_v0.13_diagnostic.json` (SHA-256 `e898969ed952afe98d38464532e7498e01f53d91624880150420cb932dda652e`); post-hoc role gate: `reports/rehearsal_v0.13_role_gate_audit.json`. Machine reports are stored locally and can be regenerated from original V0.10 checkpoints; no new trained weights are distributed.

## 4. Paired diagnostic results

| Source seed / last-step measurement | Legacy | Balanced |
|---|---:|---:|
| 1212 original QA `who` | **75%** | **100%** |
| 1213 original QA `who` | **75%** | **100%** |
| 1212 earlier grammar `who` | 28.1% | **37.5%** |
| 1213 earlier grammar `who` | 62.5% | **81.3%** |
| Passed historical *aggregate* retention gate | **0/2** | **2/2** |
| All four new questions right, reused V0.12 validation (1212) | 0/128 | **1/128** |
| All four new questions right, reused V0.12 validation (1213) | 2/128 | 2/128 |

The experiment completed in **38.6 seconds wall time** for four 160-step runs, measured including data generation and evaluation. The matched-input findings are useful evidence that correcting skill coverage reduces specific old-QA/grammar regressions; the effect on the **new** four-question rule is still negligible.

### Important negative result: retention gate was also too weak

The previous gate compared **aggregate** old order accuracy. This hid regressions on `first_who`:

| Seed, balanced policy | Starting old `first_who` | After 160 steps | Drop |
|---|---:|---:|---:|
| 1212 | 83.3% | 56.3% | **27.1 points** |
| 1213 | 80.2% | 51.0% | **29.2 points** |

Under the historical gate both balanced arms passed; under the added **per-role ±15-point order-regression limit**, **neither qualifies**. This stricter check was added *after* the pilot as an explicit audit; it is not represented as a preregistered outcome. Both historical V0.12 and V0.13 results remain research-only.

## 5. Decision

1. **Keep balanced rehearsal as the recommended scheduling policy for future new experiments**, not as an automatic model promotion. Keep `legacy` as the default only for reproducing V0.12 with exact behavior.
2. For any V0.14 experiment, require separate old-skill floors for every individual role (`who`, `action`, first/last actor, first/last action) alongside copy and language regression checks; never rely on a mean score to hide a major role loss.
3. Preregister **fresh** lexical and structural splits before any new learning experiment. Do **not** reuse the now-exposed V0.12 validation/test data for V0.14 checkpoint selection.
4. Preserve original source checkpoints; only export new model artifacts if independently tested candidates pass **all** new and old role-level gates. Do not increase model size or spend on GPU without evidence.

## 6. Verification

- New pure scheduling functions have explicit coverage, backward-compatibility, invalid-input and starvation tests; the diagnostic protocol and summary also have focused tests.
- Previous tests were run unchanged in isolated groups. **107 individual tests passed in three file groups**, including the newly introduced role regression test. A combined process did not complete within the execution window; it is **not** claimed to have passed as one command.
- No new full Library archive, no new `.pt` weights, no overwritten checkpoints, no exposed final-test training, and no official V0.3 modification.

Reproduce the *diagnostic only* after restoring the V0.10 archive:

```bash
python -m pytest -q tests/test_rehearsal_policy.py tests/test_rehearsal_study.py
python -m mentra.rehearsal_study --protocol BENCHMARK_V0.13_DIAGNOSTIC_PROTOCOL.json --report reports/rehearsal_v0.13_diagnostic.json
```

Use a new report path on repeat; the command intentionally refuses overwriting existing evidence.
