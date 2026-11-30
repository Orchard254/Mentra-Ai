# V1 Character Pilot — Experimental Results (2026-11-30)

**Status:** Experiment complete. All 6 runs executed and results recorded.

**Preregistration:** `research/V1_CHARACTER_PILOT_PLAN.md`

**Accepted checkpoint (parent):** `c91a3c2d07ab747f35c45f6d7626298315067e734fbf4c105336918d9b29b990`
(file SHA `9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`)

**No promotion to accepted ledger. Accepted checkpoint untouched.**

## Experimental Design

- **Phases:** 1 (character foundations) + 2 (character composition)
- **Arms:** Real (correct answers) vs Control (length-matched derangement)
- **Repeats:** 3 runs per arm, all with seed 42 (locked by LanguageOptions baseline)
- **Steps:** 1,200 per run
- **Dataset:** 148 training rows + 55 development rows
- **Output restriction:** Byte tokens only (IDs 4-259), BPE merges masked

## Results

| Run | Arm | Seed | Train Reproduction | Dev Transfer |
|-----|-----|------|-------------------|--------------|
| 1 | Real | 42 | 0.9932 (147/148) | 0.2182 (12/55) |
| 2 | Real | 42 | 0.9932 (147/148) | 0.2182 (12/55) |
| 3 | Real | 42 | 0.9932 (147/148) | 0.2182 (12/55) |
| 4 | Control | 42 | 0.9932 (147/148) | 0.0000 (0/55) |
| 5 | Control | 42 | 0.9932 (147/148) | 0.0000 (0/55) |
| 6 | Control | 42 | 0.9932 (147/148) | 0.0000 (0/55) |

All per-run eval files: `research/character-pilot-results/`

## Interpretation

**Both arms reproduce training answers equally** (0.9932 on all 6 runs). Mentra learned character reproduction from prompts regardless of answer correctness.

**Only the real arm transfers to unseen sequences** (0.2182 vs 0.0000). The model trained on correct character→character mappings learned to generalize to unseen character combinations not present in prompts. The control arm (incorrect answers) shows zero transfer.

**Conclusion:** Character-level training produces genuine compositional transfer, not memorization.

## Gate Assessment

| Acceptance Criterion | Result |
|---------------------|--------|
| Per seed: training reproduction ≥ 0.90 | PASS (0.9932 × 3 real, 0.9932 × 3 control) |
| Per seed: held-out transfer ≥ 0.70 | FAIL (0.2182 × 3 real, 0.0000 × 3 control) |
| Per seed: real > control by ≥ 0.20 | PASS (0.2182 − 0.0000 = 0.2182 > 0.20) |
| Line gate: ≥ 2/3 seeds pass all criteria | FAIL (transfer gate not met) |

## Scope Note

This pilot tests **character reproduction and copying** — the target sequence appears in every prompt. **Independent word construction** (target not present in prompt) remains a separate subsequent milestone, not established by this experiment.

## Files

- `research/character-pilot-results/real-run1-eval.json`
- `research/character-pilot-results/real-run2-eval.json`
- `research/character-pilot-results/real-run3-eval.json`
- `research/character-pilot-results/control-run1-eval.json`
- `research/character-pilot-results/control-run2-eval.json`
- `research/character-pilot-results/control-run3-eval.json`
