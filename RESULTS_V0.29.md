# Mentra V0.29 — Balanced old-skill rehearsal (measured, negative)

**Status:** Stage 1 NOT MASTERED. No independent final examined and no research checkpoint saved. Official V0.3 unchanged.

## Question

After V0.28b learned the narrow agent pattern perfectly on an exposed validation split but forgot older order/action roles, can **50%** old-skill replay preserve retention better than **25%** old replay at the same total 240 CPU updates?

## Frozen controlled intervention

- Source checkpoint identical to V0.28b (`fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`).
- Same train events, held-out exposed validation, two optimizer seeds, AdamW learning rate 0.0001, batch size 16, and 80/160/240 fixed checkpoints.
- V0.28b: 75% new agent skill, 10% earlier order, 10% QA, 5% copy. V0.29: 50% new, 20% earlier order, 20% QA, 10% copy. **Total training updates matched; number of new-task examples is not matched** (120 vs 180 new updates), so the experiment measures a practical fixed-budget policy change.
- Frozen before training in `BENCHMARK_V0.29_BALANCED_REPLAY_PROTOCOL.json`, protocol SHA-256 `ac169001c9249638bfb123bd4131e93cbc21ec7be8f7968d48c883eabc078ed1`. 7 targeted tests for the combined V0.28b/V0.29 files passed.
- Known validation sentences and formats were already examined in V0.28b, so this is exploratory selection/retention research, not a new independent generalization result.

## Complete one-skill accuracy and retention

| Seed | Check | New training | Validation | Older-skill retention |
|---|---:|---:|---:|---|
| 2801 | 80 | 28/40 | 14/24 | **FAIL** |
| 2801 | 160 | 40/40 | 24/24 | **FAIL** |
| 2801 | 240 | 40/40 | 24/24 | **FAIL** |
| 2802 | 80 | 34/40 | 18/24 | **FAIL** |
| 2802 | 160 | 40/40 | 24/24 | **FAIL** |
| 2802 | 240 | 40/40 | 24/24 | **FAIL** |

## Key older-skill interference

Source first-action extraction 6/8, last-action extraction 4/8, copying 12/12.
- Seed 2801 at step 160: first-action 4/8 (**drop 2**) and last-action 4/8. At step 240, first-action 3/8 (**drop 3**).
- Seed 2802 at steps 160 and 240: first-action only 1/8 (**drop 5**) and last-action 1/8 (**drop 3**).
- Copying remained 12/12 for both seeds at all measured steps. The older-skills retention sentinel is only a small diagnostic, so even a pass would not prove full retention.

## Comparison to V0.28b

- At 80 updates V0.28b was already 40/40 train, 24/24 validation. V0.29 was 28/40 and 14/24 (seed 2801), 34/40 and 18/24 (seed 2802), reflecting slower new-skill learning with fewer new examples.
- At 160 updates both policies attained 40/40 and 24/24, but **neither** preserved all earlier roles under the frozen tolerance.
- The greater replay share was not a reliable fix, and in seed 2802 it coincided with more severe action-role regression.

## Decision

**STOP:** do not increase the new-skill update count and do not move to the second skill. The next narrowly scoped study must focus on *specific older roles* that regress (`first_action`, `last_action`) using matched compute and robust role-wise retention. Consider role-balanced replay vs current coarse replay, and inspect training-source target conflicts and the older rehearsal sampling distribution before allocating more CPU.

The role `agent` is the first word in every current active training sentence. 24/24 on recombinations does **not** establish voice-invariant agents, genuinely unseen vocabulary, or broader understanding. Both optimizer seeds share one V0.10 initialization.

Execution time (training and checks, excluding process startup): 10.365 seconds. Independent final remained untouched; no weights saved.
