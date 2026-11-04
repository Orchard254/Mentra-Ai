# Mentra V0.30 — Replay coverage and older-skill forgetting

**Status: EXPLORATORY, NO MASTERY.** Stage 1 remains blocked, official V0.3 unchanged, independent final not examined, no new weights saved.

## Research question and critical source audit

V0.28b and V0.29 both achieved perfect agent-extraction accuracy on exposed validation but regressed older order/action roles. Investigation of the actual rehearsal sampler (`mentra.semantic_factors_v025.replay_batch`) revealed that historical order tasks are drawn using `rng.randrange(12)` even though `build_dataset(910)['train'][role]` contains **840 distinct entries per role**. Thus original order rehearsal repeatedly draws from only the **first 12/840 (1.43%)** possible items for each of four roles. QA rehearsal also samples only the first 48 of 72 items per role; copying only the first 300 of 1,500. V0.30 changes **only** older order-item coverage so the causal question remains narrow.

The archival source checkpoint already had weak historical performance: on an expanded 32-example-per-role diagnostic, first_who **26/32**, last_who **0/32**, first_action **17/32**, last_action **17/32**. Old QA action was **0/8** on the historical sentinel. **Several supposed prerequisites were never shown to be mastered**, so a gate intended to preserve them cannot be interpreted as evidence of accumulated mastery.

## Preregistered controlled test

- Frozen GitHub protocol: `BENCHMARK_V0.30_REPLAY_COVERAGE_PROTOCOL.json`; canonical embedded `protocol_sha256` = `68ffe3a28e1306b6b5ce2b3d98877ebf8650527b838e6b3a134288af578af326`.
- Original historical checkpoint SHA-256 verified: `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- CPU, two optimizer seeds **2801** and **2802** sharing this same source initialization, 240 updates each for two arms, 16 examples per minibatch, AdamW rate **0.0001**, no parameter increase.
- Exactly matched **15 new agent batches, 2 historical order batches, 2 old QA batches, 1 copy batch** per 20 steps. Identical new-task minibatches, old QA/copy minibatches, historical order-role selections, source weights and optimizer settings. The *only intervention* is which historical order example index is drawn.
- **first12:** exact V0.28b narrow sampler, old order indices 0..11. **full840:** sample uniformly from all 840 available old-order training items for the matched roles. It does **not** mean all 840 items were visited; each role received ~84–106 samples across 240 steps and 77–97 distinct items in the widened arm.
- Scores at fixed steps **80,160,240**: training skill (40), exposed new-event validation (24), historical eight-item sentinels, and separately an expanded **32-example-per-role** historical order diagnostic. All these older and agent validation families are *exposed diagnostic sets*, not a fresh independent test. No adaptive checkpoint selection or sealed final read.

## Exact reproduction of the narrow control

The `first12` arm **exactly reproduced all V0.28b recorded training, validation, older-skill sentinel, and final-step training-loss values** for both seeds at all three checkpoints. This is a strong internal regression test of our new code and source model, not independent statistical replication.

## Results at the final fixed checkpoint (step 240)

| Measure | Seed 2801: first12 | Seed 2801: full840 | Seed 2802: first12 | Seed 2802: full840 |
|---|---:|---:|---:|---:|
| New agent training | 40/40 | 40/40 | 40/40 | 40/40 |
| Exposed agent validation | 24/24 | 24/24 | 24/24 | 24/24 |
| Old first_action, eight-item sentinel | 4/8 | 4/8 | 3/8 | 4/8 |
| Old last_action, eight-item sentinel | 2/8 | 5/8 | 3/8 | 4/8 |
| Expanded first_action | 10/32 | 12/32 | 11/32 | 10/32 |
| Expanded last_action | 13/32 | 21/32 | 15/32 | 13/32 |
| Historical retention gate | **FAIL** | **FAIL** | **FAIL** | **FAIL** |

The expanded last_action improvement in seed 2801 did **not** reliably replicate in seed 2802, where the wider sampler did worse than the narrow one. Other roles remain weak. Even with broader sampling, every checkpoint in every arm failed the retention gate. This experiment therefore does **not** establish that replay coverage alone prevents forgetting.

## Interpretation: what we know and do not know

**Verified fact:** The prior old-order replay restricted sampling to the first 12 of 840 training entries per role, and the new experiment matched other training factors. **Measured fact:** Broader exposure changed old-role outcomes but failed to give robust retention across both seeds. **Hypothesis, not proved:** Learning a new first-token/agent rule competes with the model's representation of action positions or with the limited rehearsal of weak historical skills. A separate mechanism study would be required to identify actual shared-parameter gradient interference.

**Methodological caution:** Multiple old skills started near zero or halfway on a larger diagnostic. `first_who` at 26/32 is the strongest of the four historical order roles; `last_who` 0/32 was not established. Protecting all earlier scores from *decline* is reasonable as a stability guard, but it is not an appropriate definition of *mastery* for skills that were already unmastered. More iterations using the same already-exposed role sets would risk tuning to the test.

## Efficient next decision

1. **Stop replay-ratio/coverage sweeps on this exposed benchmark**. The narrow sampling bug should be corrected in any future rehearsal pipeline, but the fix is **not a validated learning breakthrough**.
2. Audit the *initial mastery inventory* of the official model and research sources, and distinguish **mastered, partially learned, and unlearned** patterns on fresh, source-independent splits. Do not call an old skill mastered merely because a previous experiment named it.
3. Define Stage 1 on a genuinely fresh training/validation/test family. Require a single pattern to generalize to new identities and swapped roles before teaching Stage 2. Only require retention of **previously established** skills, while separately monitoring all others for regressions.
4. Consider narrow-to-wide replay coverage and explicit historical-role balance as future *frozen, controlled* candidates after the new gate exists. Do not promote research weights, enlarge the model, or start autonomous question generation yet.

**Integrity checks:** `12 passed` across the V0.28b, V0.29 and V0.30 tests. Frozen protocol and local source checkpoint verified; no independent final scored and no weights saved. Original source checkpoint remains unchanged.
