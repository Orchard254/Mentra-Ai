# Mentra V0.22 — Training-semantics factorial analysis of a structural failure

**Disposition:** Completed post-hoc CPU-only diagnosis. No candidate was selected; no fresh validation or independent final test was scored; no new model weights saved or official V0.3 change.

## Question

V0.21's reduced-learning-rate student could answer all four actor/action questions in the unseen format `{a1}:{b1} > {a2}:{b2}.` but not in `A:{a1}/{b1}; B:{a2}/{b2}.`. Which surface elements track this failure? Rather than tune training on the already exposed evaluation results, V0.22 replays **exactly the original training schedule** and scores only the **two original trained semantic pairs** in their original and reversed event order.

The eight prespecified 2×2×2 conditions toggle (1) labels `A:`/`B:`, (2) actor/action separator `:` versus `/`, and (3) event joiner ` > ` versus `; `. Each condition has **four sentences × four greedy QA questions**. The four actual training formats are separate controls. There are **zero held-out semantic pairs**, so this is **not generalization evidence**.

## Protocol chronology and measurement repair

1. Initial protocol `BENCHMARK_V0.22_DIAGNOSTIC_PROTOCOL.json` frozen **before any training/inference**, GitHub commit `35d463f0315d5dfbd9e56398471aab2c7c169d2e`, self-hash `a65d95ec4cf9ae960119514fb496ee9e99cde79b569a37fe7b8afce788f43218`.
2. First invocation failed **before optimizer updates**. The report adapter erroneously tried to retrieve a `roles` key from a family score. The underlying evaluator instead stores one key per role. **No initial result was generated**.
3. Corrected only that score-shape mapping, added a dedicated shape-regression test, froze an explicit **repaired** protocol `BENCHMARK_V0.22b_REPAIRED_PROTOCOL.json` **before retry**, GitHub commit `9dc21563e21bbbcf1f46df9cd2922d91333fba3c`, self-hash `7db57d6cd48ff6f1035ad31cacbf7e288289c89ebe9bf3f0155d0ed1f31e4ae5`. The original remains committed. The two protocol files differ only in source-code SHA-256 and protocol self-hash. No hypothesis, data or scoring threshold changed.

Two fixed optimizer seeds **2120 and 2121** were reproduced from the original V0.10 contrastive source checkpoint (SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`). Per seed: **120 AdamW updates**, LR **0.00010**, batch 16, clip 1, original V0.19 four training formats, old-skill replay unchanged (72 new/48 rehearsal updates). No training examples were added, and no ablation result influenced training.

## All-four-correct training-semantics results, out of four sentences per condition

| A/B labels | Pair delimiter | Event joiner | Seed 2120 | Seed 2121 |
|---|---|---|---:|---:|
| None | `:` | `>` | 3/4 | **4/4** |
| None | `:` | `;` | **4/4** | **4/4** |
| None | `/` | `>` | **0/4** | 1/4 |
| None | `/` | `;` | 1/4 | 1/4 |
| `A:`/`B:` | `:` | `>` | 2/4 | 1/4 |
| `A:`/`B:` | `:` | `;` | 2/4 | 1/4 |
| `A:`/`B:` | `/` | `>` | **0/4** | **0/4** |
| `A:`/`B:` | `/` | `;` | **0/4** | **0/4** |

**Before training, all eight conditions were 0/4 for both seeds.** This includes only known train semantic pairs; the V0.21 validation *formats* are already exposed. As a useful contextual control, original training formats scored:

| V0.19 training template | Seed 2120 | Seed 2121 |
|---|---:|---:|
| `{a1}:{b1}; {a2}:{b2}.` | 4/4 | 4/4 |
| `{a1}/{b1} > {a2}/{b2}.` | **0/4** | **1/4** |
| `A:{a1} {b1}; B:{a2} {b2}.` | 4/4 | 4/4 |
| `{a1} {b1}; next {a2} {b2}.` | 4/4 | 4/4 |

The most important finding is that **the slash-separated training format itself did not reliably fit**, even though it was included in the lessons. The model does not simply reject unfamiliar structures; it disproportionately fails one particular taught representation.

### Descriptive paired ablations

Each effect is computed by toggling one factor while keeping the other two factor settings fixed. Average difference in *number of fully correct sentences per four*:

| Toggle | Seed 2120 | Seed 2121 | Mean across seeds |
|---|---:|---:|---:|
| Change actor/action separator from `:` to `/` | **−2.50** | **−2.00** | **−2.25** |
| Add `A:` and `B:` prefixes | −1.00 | −2.00 | −1.50 |
| Change event joiner from `>` to `;` | +0.50 | 0.00 | +0.25 |

This favors **pair-separator and positional/cue interference** as the next diagnosis, not event-order joiner alone. The role breakdown is more informative: all eight variants in both seeds got **4/4 first-actor** answers correct; slash+labels degraded **first-action and last-action** severely (both near zero), while second-actor accuracy was often intact. These observations describe output behavior, **not the mechanism inside the Transformer**.

### Earlier-skill retention

The reproduced reduced-rate **seed 2121** step120 passed all pre-existing retention gates. Seed **2120** step120 **failed** individual first-actor and first-action order gates by **17.7** and **22.9 percentage points** respectively. This is consistent with V0.21 and is **not** evidence of retention-safe improvement across both seeds.

## Caveats

- The structural contrasts are **post-hoc**: the endpoint formats were already exposed in V0.21, and all semantic pairs here were part of training. No independent checkpoint selection or final-test claims are permissible.
- Only four correlated sentences per condition and two optimizer seeds from the same starting weights. Treat matched differences as descriptive, not significance-tested causal estimates.
- Labels alter token count and absolute positions; `:` and `/` also have different exposure histories. Factorial toggles isolate observable surface changes, **not internal causal mechanisms**.
- V0.21's **independent final test remains sealed**. None of V0.22's eight templates may be reused as fresh benchmark formats for selecting future models.
- No change in loss function, model architecture, optimizer, training schedule, model weights or released V0.3 checkpoint.

## Recommended next step

**Stop expanding the syntax template catalog.** Conduct a tiny **training-only**, matched-token-exposure study to determine whether equalizing slash/colon supervision and actor/action role balance improves learning on *both* original training formats, with explicit per-role retention. Only then freeze entirely novel families and semantic combinations for prospective validation. No GPU or larger model is yet justified.

## Reproducibility

```bash
python -m pytest -q tests/test_format_factorial_v022.py
python -m mentra.format_factorial_v022 --protocol BENCHMARK_V0.22b_REPAIRED_PROTOCOL.json --output benchmarks/v0.22_reproduction.json
```

The script refuses to overwrite an existing report and checks code, original source checkpoint and the complete frozen training/data protocol. Raw per-role counts and all matched contrasts are in `benchmarks/v0.22_factorial_diagnostic.json`.
