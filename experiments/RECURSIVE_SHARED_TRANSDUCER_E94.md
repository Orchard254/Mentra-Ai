# Mentra E94 — Frozen neural transducer, same-type recursive reuse

**Status: exploratory partial success; strict per-seed reliability gate FAIL.**

## Question

Can an operation learned from labeled two-symbol observations be frozen and **reused on its own output**, creating progressively longer sequences without new weights or retraining?

## Controlled protocol

1. **Stage 1:** Train neural representations of A–Z from 26 supervised identity labels. Verify 26/26, fingerprint, freeze all parameters.
2. **Stage 2:** Train a new, shared neural transducer (491 new trainable parameters) from **156 labeled examples** (e.g. `A, M -> AM`), using **CTC loss on output strings**, with no named JOIN target and no teacher-supplied input-to-output pointer or keep/drop labels. Reserve **80 distinct development pairs and 440 fully withheld ordered pairs**.
3. **Stage 3:** Freeze Stage 2. Apply the same neural weights to **2+2, 4+4, 8+8 and 16+16** sequences; 70 cases per length/seed. Also test 80 entirely model-generated recursive chains per seed: 1+1 -> 2, 2+2 -> 4, 4+4 -> 8, 8+8 -> 16. Feed model outputs (not teacher strings) back to the **same** module; **zero additional optimizer steps**.
4. Compare with controls trained on **shuffled output labels**, and with reversed-order labels to expose the architecture's hypothesis-class limitations. Repeat across five fixed seeds 20261113–20261117. Fixed Stage 2 budget 260 updates. No GPU or external API needed.
5. Report per-seed failures. Require >=95% **for every seed** on pair generalization and every recursive sequence length; exact old-weight hashes must remain unchanged.

### Crucial inductive bias

**This is not general, unconstrained JOIN discovery.** The input serializer presents the two input sequences already in order with a delimiter and gap frames. The model is a **monotone framewise neural emitter + CTC blank-collapse decoder**, predisposed to copy the ordered stream and omit the delimiter. It learns symbol emissions and blank behavior from labeled output strings, not an arbitrary algorithm. Input/output targets and output lengths are **not passed at inference**. The format itself makes JOIN easy and non-monotone REVERSE largely impossible. No permanent new neurons are created for each output.

## Five-seed local CPU results

| Seed | Unseen 1+1 pairs (440) | 2+2 (70) | 4+4 (70) | 8+8 (70) | 16+16 (70) | End-to-end 16-letter chains (80) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20261113 | 440 | 70 | 70 | 70 | 70 | 80 |
| 20261114 | 440 | 70 | 70 | 70 | 70 | 80 |
| **20261115** | **410** | **56** | **53** | **47** | **23** | **69** |
| 20261116 | 440 | 70 | 70 | 70 | 70 | 80 |
| 20261117 | 440 | 70 | 70 | 70 | 70 | 80 |
| **Mean exact accuracy** | **98.6%** | **96.0%** | **95.1%** | **93.4%** | **86.6%** | **97.25%** |

**Four of five seeds passed all main gates; the overall strict reliability criterion FAILED.** The failed seed overgeneralized incorrectly on a fraction of letters and worsened with longer direct outputs. The recursive-chain test has a different distribution and should not be confused with the direct 16+16 test.

Negative controls: shuffled-target learners achieved **0.45% mean** pair accuracy; reversed-target learners achieved approximately **0.09% mean** on reversed held-out targets. The reversed result is a **limitation** of the monotone architecture, not a sign of broadly learned operation selection. The same stage-1 alphabet and frozen weights are supplied to all controls.

**All 26 primitive labels learned correctly in each seed.** Stage-1 and Stage-2 weight hashes remained unchanged during all recursive evaluation. The Stage-2 transducer has **491** new trainable parameters and **0** new trainable parameters in Stage 3.

**Eight focused local `pytest` tests passed**, including a regression test that demands the failed seed remain visible. Full repository test suite and hosted GitHub Actions are not independently verified.

## Interpretation

This is evidence that a **learned neural transducer can provide reusable, frozen computation whose output type is accepted as the same module's input**. Compared with E93's 13.5% mean zero-shot 2+2 result, the new architecture demonstrates how **inductive bias** controls whether learned weights can generalize compositionally. These are different architectures and datasets, so the headline rates are **not a matched controlled comparison**.

It **does not** prove autonomous discovery of general reusable operators, unrestricted structure creation, linguistic semantics, or progressively lower total memory/compute. Most of the ordered-combination structure is provided by serialization and monotone CTC decoding, even though the emitter weights are trained from output labels.

**No official Mentra F1/CODE -> F2/COPY checkpoint, N2.1 protocol, mainline learning code, or accepted weights have been changed. This PR must remain draft and unmerged.**

## Reproduce locally

From repo root with Python, PyTorch, pytest installed:

```bash
python experiments/emergent_recursive_composition_e94.py --seeds 20261113 20261114 20261115 20261116 20261117 --steps 260 --output e94_full_results.json
python -m pytest tests/experimental/test_emergent_recursive_composition_e94.py -q
```

## Next scientific question

Remove the **ordered-stream serialization shortcut**. Supply two independently represented neural structures, require the learner to infer ordered composition from their outputs, and test whether the same learned capability transfers without task-specific preordering. Include a structural non-JOIN control and a comparison to training an equally sized module from scratch. Gate all seeds before promoting the stage.
