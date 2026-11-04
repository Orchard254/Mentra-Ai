# Mentra V0.11d — Post-hoc failure taxonomy

**Status: CLOSED diagnostic; no training or model promotion.** This is complementary to the existing V0.11c matched-lexeme, format-only analysis; it does not replace that report. The official Mentra V0.3 model is unchanged. No checkpoint was created, altered or selected.

## Question

When the V0.10 research checkpoints failed the frozen V0.11b first/last two-event evaluation, did they principally choose the *other event's* correct actor/action, mistake an action for an actor, or generate an answer that did not exactly match any of the four input spans?

## Protocol and audit integrity

- Reuse the **already exposed** V0.11b validation and final examples only for retrospective diagnosis. This is **not a fresh test** and must not be used for training, checkpoint selection or claims of improved generalization.
- Run deterministic greedy decoding (maximum nine answer bytes) from the four original V0.10 research checkpoints; preserve their exact SHA-256 hashes. Each input has two different actors, two different actions, and four corresponding questions.
- Count errors in mutually exclusive categories: correct span; the other event's span of the same type; the opposite role type; empty answer; other generated string.
- Independently regenerate the frozen words, templates and counterfactual event-order swaps. Assert that every reconstructed exact-match score agrees with the published `benchmarks/v0.11b_frozen_audit.json` (overall, role and family) before accepting the diagnosis.
- Check sequence length; all final prompts were at most **51 UTF-8 bytes** (including the question), and prompt-plus-target-and-newline sequences were at most **56 bytes**. Therefore, the 64-byte context does **not truncate the input prompt** in these particular test cases. With nine generation bytes, decoding also remains below 64.

## Final-test error taxonomy — aggregated over four checkpoints

Each row comprises **768 correlated predictions**: 192 final-test sentences per checkpoint × four V0.10 checkpoints. Columns are mutually exclusive and sum to 768.

| Requested answer | Correct | Other event, same type | Wrong type | Empty | Other generated text |
|---|---:|---:|---:|---:|---:|
| First actor | 200 | 0 | 139 | 0 | 429 |
| **Last actor** | **21 (2.7%)** | **6** | **37** | **3** | **701 (91.3%)** |
| First action | 348 | 13 | 11 | 0 | 396 |
| Last action | 373 | 0 | 18 | 0 | 377 |
| **All questions** | **942/3,072 (30.7%)** | **19** | **205** | **3** | **1,903** |

The number of completely correct four-question sentences stayed **0/768** across these four checkpoint/final-set combinations; this reproduces V0.11b.

## Validation comparison — same four checkpoints

| Requested answer | Correct / 768 | Other generated text / 768 |
|---|---:|---:|
| First actor | 551 | 213 |
| Last actor | 408 | 350 |
| First action | 188 | 494 |
| Last action | 310 | 373 |

The contrast is severe: final *last actor* exact answers collapse from **408/768** on validation to **21/768** on final test. All four checkpoints displayed the effect. Other role scores change in different directions, reinforcing that structure and decoding behavior are entangled.

### Illustrative model output (post-hoc)

For the seed-1112, contrastive checkpoint, the sentence `Case I chch fhgi; case II begc icab.` has last-actor target `begc`, but the model generated `bhgi`. In another final format, the same model tended to generate four-character strings such as `afeg` despite the requested last actor being an entirely different input word. These are **literal observed outputs**; their existence does not establish *why* the model generated them.

## Interpretation and next experiment

**Verified:** The failure is **not mainly picking the opposite event's existing actor**. On final last-actor questions, only **6/768** incorrect responses exactly matched the first actor, whereas **701/768** matched none of the four input spans. The model is frequently failing to emit an exact input span at all.

**Not established:** The audit cannot tell whether the model internally represents the correct role but fails during unconstrained byte generation, or whether it lacks the underlying role mapping. The latter remains plausible; these are short synthetic tests with highly correlated observations.

**Decision:** No new full training run. The next *bounded*, diagnostic-first experiment should compare unconstrained greedy output with **predefined candidate-span scoring** on entirely separate, newly frozen formats. Constrained candidate ranking could isolate the decoding-versus-selection problem, but any performance gain would be evidence for this narrow architecture and benchmark only. Do not tune on the now-exposed V0.11b examples. Keep retention checks and V0.3 release gate intact.

## Reproduce

Requires the preserved V0.10 checkpoints restored from the Library artifact archive. From a clean repo plus weights:

```bash
python -m pytest -q tests/test_error_audit.py
python -m mentra.error_audit \
  --protocol BENCHMARK_V0.11b_PROTOCOL.json \
  --reference benchmarks/v0.11b_frozen_audit.json \
  --output benchmarks/v0.11d_posthoc_error_audit.json
```

The program refuses to overwrite an existing report, checks source checkpoint hashes against the earlier frozen audit and verifies that all scores reproduce V0.11b. The research report is machine-readable at `benchmarks/v0.11d_posthoc_error_audit.json`. It includes the full per-family breakdown for both validation and final splits.
