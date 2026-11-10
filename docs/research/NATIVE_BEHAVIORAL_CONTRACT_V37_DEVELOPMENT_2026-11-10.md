# Mentra V37 — developmental offline baseline and source lock

2026-11-10. **Development ONLY** (seeds 57001–57003). Existing PR #26 remains draft/unmerged. This is a proxy study, not another trained native MentraLM result.

## Remote-verified source lock before reserved seeds

- `mentra/behavioral_contract.py`: Git blob `0f00c8bf29dc7495ddcadffa8a4e155c87221ea7`
- `mentra/behavioral_contract_study.py`: `a268859ac91fc0a55e9521b60ed73b87ea08daf4`
- `tests/test_behavioral_contract.py`: `485cd326b528847c6bdab0c8f7c8022babbacdc5`
- `tests/test_behavioral_contract_study.py`: `c3fc6091976ed77582a3a9b5198e62e9bd9539c1`

All **four of four** remote GitHub blob SHA-1 values were fetched back and matched files executed in the isolated local workspace. Before scoring any fresh seeds, run `python -m unittest discover -s tests -p 'test_behavioral_contract*.py' -v`: **16/16 local development tests PASS**, including sample size, exact hidden mismatch, unknown vocabulary refusal, pair disjointness and unsolved future truth shift. This does not verify the full original repository CI.

## Pre-fresh developmental results (three seeds)

Each entry is `reuses/3 ; teacher-label requests total` for the named auxiliary task, which is not a real additional model-training stage.

| Arm | REPEAT | FORM_EXCEPTION | NOUN_EXCEPTION | UNSEEN_NOUN | UNSEEN_VOICE | FUTURE_TRUTH_SHIFT |
|---|---|---|---|---|---|---|
| quality96 | 3/3; 450 | 0/3; 67 | 0/3; 328 | 0/3; 0 | 0/3; 0 | 3/3; 450 |
| exact | 3/3; 1,056 | 0/3; 67 | 0/3; 290 | 0/3; 0 | 0/3; 0 | 3/3; 1,056 |
| full96 | 3/3; 1,056 | 0/3; 1,056 | **3/3; 1,056** | 0/3; 0 | 0/3; 0 | 3/3; 1,056 |

Unknown nouns and voices were `EXPAND_REPRESENTATION`, not a newly trained route. The 96% full-label baseline can knowingly accept a rare noun difference because its contractual tolerance permits it; the strict exact arm cannot. All three arms accept the undetectable future truth shift because current labels are identical. The quality96 arm's favorable 0/3 rare-noun acceptance is **developmental**, not evidence of exact equivalence, and future fresh-seed results are not yet observed.

The study uses a *perfect prewritten AGENT pointer proxy* as the existing route, not native trained model predictions. It demonstrates a verifiable control interface and cost/uncertainty accounting, not improved neural understanding or a new independent mechanism for mastering skills. Fresh five seeds and their verdict remain preregistered in `NATIVE_BEHAVIORAL_CONTRACT_V37_PREREG_2026-11-10.md`.
