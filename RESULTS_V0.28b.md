# Mentra V0.28b — One-pattern mastery gate (measured, not promoted)

**Status:** NOT MASTERED; formal progression to the next skill blocked. No model weights saved or released.

## Protocol and integrity

- The original V0.28 attempt failed during the first retention scoring because the historical copy sentinel is an integer rather than a fraction string. No V0.28 evaluation report or model weights were written. The bug was corrected, unit-tested and a new `V0.28b` protocol frozen **before rerunning**.
- CPU-only AdamW, two optimizer seeds (`2801`, `2802`) sharing one V0.10 contrastive source checkpoint; 16 examples per minibatch, learning rate 0.0001, at most 240 updates per seed.
- Freeze: `BENCHMARK_V0.28b_AGENT_MASTERY_PROTOCOL.json`, SHA-256 of canonical protocol: `7f8c42a7bf3fc254d4ac950dfd077832200c18088d2328a8ec10245c3640b856`.
- New skill: extract the **agent** from a 3-token *active* synthetic event. Agent coincides with first entity in this one format; this is not abstract agent understanding.
- Fixed curriculum: 75% new-task minibatches, 10% earlier-order, 10% QA, 5% copying; same old-skill sentinel across checks.
- 40 training sentences and 24 distinct validation sentences, all source-excluded synthetic combinations; reversal counterfactuals included. Independent final contains 26 sentences plus 6 unseen-name stress cases and **was never scored**.
- Stage graduation requires at a fixed check: training >=38/40, validation >=22/24, and every old skill/copy sentinel declines no more than 1 correct item. Both seeds must pass before the final can be read. Final requires >=24/26 and unseen names >=5/6 per seed.

## Results

| Source/seed/check | Training agent | Held-out agent | Retention gate | Eligible |
|---|---:|---:|---|---|
| Starting checkpoint | 0/40 | 0/24 | Reference | No |
| 2801, step 80 | 40/40 | 24/24 | FAIL | **No** |
| 2801, step 160 | 40/40 | 24/24 | FAIL | **No** |
| 2801, step 240 | 40/40 | 24/24 | FAIL | **No** |
| 2802, step 80 | 40/40 | 24/24 | FAIL | **No** |
| 2802, step 160 | 40/40 | 24/24 | FAIL | **No** |
| 2802, step 240 | 40/40 | 24/24 | FAIL | **No** |

## Retention failures

Historical source sentinels: `first_who` 7/8; `last_who` 0/8; `first_action` 6/8; `last_action` 4/8; old QA who 2/8; old QA action 0/8; copying 12/12.
- Seed 2801 at steps 80,160,240: previous `first_action` fell to 4/8 (drop 2), and `last_action` to 2/8 (drop 2) at every check.
- Seed 2802 at step 80: `first_action` fell to 2/8 (drop 4) and `last_action` to 1/8 (drop 3). Later checks still failed `first_action` retention.
- The old copying sentinel held at 12/12 in both seeds. The small older-skill samples do **not** establish complete retention even if passed.

## Interpretation and next decision

**Measurable progress:** Within this narrow active-syntax task, 80 updates were sufficient for complete recombination-val accuracy in both seeds. This proves trainability of the specified behavior on known vocabulary/format, not transfer across voice, negation, unseen names or independent initializations.
**Missing foundation:** Adding a new one-pattern skill erased a portion of existing older action extraction. Sequential mastery must be retention-constrained rather than one-task accuracy constrained.
**Next experiment:** Keep the same new skill fixed and test a *predeclared* stronger old-skill replay schedule against the V0.28b reference, checking identical held-out groups and an untouched independent final only if all gates pass. Do not move to patient/voice/negation yet. Do not add parameters, new tools or a more complicated teaching system.

**Preserved:** Research-only metrics and code, source checkpoint unchanged; independent final `False`; `stage1_mastered=False`.

Measured runtime for training+checks (excluding startup): 8.956 seconds.
