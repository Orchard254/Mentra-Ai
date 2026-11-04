# Mentra V0.18 — Tiny combinatorial transfer vs unseen structural syntax

**Status:** completed, one-time research-only transfer audit. **No new checkpoint, model release, or external teacher.** Official stable checkpoint remains V0.3.

## Question

After the V0.17 model fits 16 questions on four deliberately tiny sentences, can it apply the same first/last actor/action operation to **new combinations of already-trained synthetic words**, and does that capability survive a change in the sentence format?

This study distinguishes **combinatorial recombination** (new co-occurrences of known words) from **structural transfer** (the same roles expressed in other formatting). Neither measures general English understanding.

## Precommitted protocol and rules

- `BENCHMARK_V0.18_PROTOCOL.json` was frozen on the GitHub research branch **before any V0.18 gradient update or holdout inference**, commit `d4eee285a1f02879ec850ecf7f1c4084f32830cd`; internal spec SHA-256 `a4a257972a08ea10c233f8b18297265397d2c848db3125580daf6f9725481047`.
- Exact source model `checkpoints/seed1012/mentra-v0.10-contrastive.pt` SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18` verified unchanged.
- Reuse the **exact V0.17 four training sentences**, two word-pairs and their counterfactual reversals, yielding 16 supervised first/last actor/action answers. Existing 254,592-param byte-level Mentra architecture, 64-byte context, AdamW LR 0.001, full batch size 16, gradient clip 1.0, seed 1717. **Exactly 40 CPU steps**, checks at 0, 20 and 40. Only training data determine the stopping step; no weights saved.
- A separate, frozen heldout set consists of three **non-overlapping sentence partitions** with exactly four question labels and a verified oracle for every sentence. All words were already present in the 16 training answers; no new vocab is introduced:
  1. **Untrained cross-pair recombination, trained format:** 4 new semantic pairs × reversed order = 8 sentences, 32 questions, original colon/semicolon template.
  2. **Trained semantic pairs, two untrained formats:** 2 trained pairs × reversed order × 2 new templates = 8 sentences, 32 questions.
  3. **Cross-pair recombination in the two new formats:** 4 new semantic pairs × reversed order × 2 new templates = 16 sentences, 64 questions.
- The **source model and fitted model were scored on heldouts only after 40 training updates**. No checkpoint or hyperparameter selection uses heldout answers. The holdout prompts exist in the frozen specification; they were not passed through the training optimizer. These specific test templates and pairs are now exposed and must not be recycled to choose future approaches.

## Observed result

| Dataset | Source complete sentences | Fitted complete sentences | Source exact questions | Fitted exact questions |
|---|---:|---:|---:|---:|
| Four original training sentences | **0/4** | **4/4** | 8/16 | 16/16 |
| New combinations, familiar format | **0/8** | **7/8** | 18/32 | 31/32 |
| Trained combinations, new formats | **0/8** | **0/8** | 3/32 | 7/32 |
| New combinations, new formats | **0/16** | **0/16** | 6/64 | 17/64 |

The fitted model mastered all 16 training answers at step 20 and maintained it at step 40. CPU training time: approximately **0.97 seconds**, excluding loading and test-run overhead. The out-of-sample recombination result reflects *one model* and just **four reversed pair groups**; opposite orderings are correlated.

### Interpretation

**Verified:** At this tiny scale, learning from four original sentences led to **31/32 exact answers** and **7/8 complete sentences** for unseen combinations in the **same** surface format. This is a meaningful, sharply constrained improvement beyond memorizing the exact full training prompts. The original source model answered 18/32 questions but 0/8 complete sentences in that recombination condition.

**Also verified:** The very same fitted model scored **zero complete sentences** in either unseen structural-format condition. It got some individual questions right (7/32 and 17/64), but did not reliably apply all four roles together.

**Not established:** Recombination of new vocabulary, general transfer to natural language, full causal reasoning, robustness across source seeds, or preservation of earlier QA/grammar/order skills. This 40-update tiny-fit test deliberately omits rehearsal and old-skill retention. A positive score on eight related sentences is **not** a stable new released ability.

**Potential mechanisms, not demonstrated:** The model could be copying tokens into familiar positional slots, using colon/semicolon formatting cues, or learning a limited local role rule. The study cannot distinguish those internal hypotheses. Correlated reversed examples and the existing source checkpoint's prior synthetic training history further limit conclusions.

## Decision

- **Do not promote** this checkpoint; it was not saved and has no old-skill retention checks.
- **Do not claim general syntax generalization**, and do not tune on the exposed two new templates.
- The next smallest useful step should isolate *format transfer*: introduce one carefully controlled alternative template during training while holding the actor/action corpus, learning budget and rehearsal constant; freeze distinct new validation/test formats **before training**.
- Only after consistent multi-seed format transfer and old-skill retention should we consider scaling this curriculum or changing the network architecture.
- Preserve source, frozen protocol, tests and this small JSON report in GitHub. No additional Library checkpoint archive is warranted.

## Reproduction

With V0.10 weights restored (see `ARTIFACT_HANDOFF.md`):

```bash
python -m pytest -q tests/test_recombination_v018.py
python -m mentra.recombination_v018 --protocol BENCHMARK_V0.18_PROTOCOL.json --output benchmarks/v0.18_transfer_probe_repeat.json
```

The original run did not write checkpoints. Repeating a test whose examples are already public is a reproducibility check, **not a new independent evaluation**.
