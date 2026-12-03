# Diagnostic Report: Sequential Composition Experiment Generation Failure

**Run ID**: `20261203T203328Z-a728bf49d2b4`  
**Branch**: `experiment/sequential-learned-composition` @ `b6d825a4`  
**Date**: 2026-12-04

---

## Executive Summary

**Root Cause**: The experiment design has a fundamental mismatch between the **tokenizer/model training** (byte-level BPE on character data) and the **evaluation protocol** (word-level structured response format requiring 83 exact tokens). The training budget (8 steps × 512 tokens = 4,096 supervised tokens/stage) is orders of magnitude too small for a 4.46M-parameter model to learn the 83-token response format autoregressively.

**All 20 condition-seed pairs produced 100% malformed responses** despite substantial training loss reduction (e.g., `shared` S1 loss: 11.2 → 5.2). The model learns to minimize next-token prediction loss on answer-masked windows but cannot generate the required format.

---

## Evidence from Phase-1 Run

### Generated Outputs (All Malformed)
| Evaluation Type | Example Output | Pattern |
|-----------------|----------------|---------|
| Composition | `"EEWNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN"` | Repetitive E/W/N bytes |
| S3 Acquisition | `"EWNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNN"` | Repetitive E/W/N bytes |
| S2 Acquisition | `"CCOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO"` | Repetitive C/O bytes |
| S1 Acquisition | `"q"` | Single byte |
| Negative Controls | `".AANNWNWNWNCOWNCOWNCOWNCEWNCEWNCEWNCECECECECECECECECECECECECECEECEECEECEECEECEEC"` | Repetitive mixed bytes |
| Unfamiliar | `"GNNWNWNNCOWNNCOWNNCEWNNCEWNNCEWNNCEWNNCEWNNCEEWNNCEECEECEECEEEECEECEECEEEECEEEEE"` | Repetitive mixed bytes |

### Training Loss Reduction (Real but Misleading)
| Condition | S1 Loss (start→end) | S2 Loss | S3 Loss |
|-----------|---------------------|---------|---------|
| `shared` | 11.23 → 5.23 | 5.24 → 4.27 | 4.00 → 3.32 |
| `shared-replay` | 11.23 → 5.31 | 5.15 → 4.21 | 3.99 → 3.28 |
| `shared-small` | 11.23 → 10.84 | 10.63 → 10.15 | 9.84 → 9.31 |
| `stable-adaptive` | 11.23 → 11.19 | 11.04 → 10.77 | 10.54 → 10.02 |

**Key observation**: `shared`/`shared-replay` show large loss reduction but **zero accuracy**. `shared-small`/`stable-adaptive` show minimal loss reduction (constrained parameter budgets: 8,192 vs 4,458,752).

---

## Root Cause Analysis (Ranked Hypotheses)

### 1. Tokenizer–Protocol Mismatch (Primary)
- **Tokenizer**: Byte-level BPE (ByteBPE) trained on `character-cvc-assembly-v1` character data. Vocabulary = 4,096 byte/byte-pair tokens. **No word-level tokens** for "RECOGNITION", "KNOWN", "ANSWER", "KNOWNNESS_CONFIDENCE", "ANSWER_CONFIDENCE".
- **Protocol**: Requires generating exactly 83 tokens forming:
  ```
  RECOGNITION: KNOWN
  ANSWER: p
  KNOWNNESS_CONFIDENCE: 1.000000
  ANSWER_CONFIDENCE: 1.000000
  ```
- **Result**: Model must emit 83 specific byte tokens in exact sequence. No single token represents "RECOGNITION:" — it's 12 byte tokens.

### 2. Training Budget Grossly Insufficient (Primary)
- **Supervised tokens/stage**: 4,096 (8 steps × 512 token_budget)
- **Tokens per response**: 83 (answer portion only, after "Student: ")
- **Effective training examples/stage**: ~49 (4,096 ÷ 83)
- **Model capacity**: 4.46M parameters
- **Required**: Learning a rigid 83-token format from ~49 examples is impossible for this model size.

### 3. Teacher-Forcing vs. Autoregressive Generation Mismatch
- **Training**: Answer-masked windows (`answer_windows`) supervise **only the answer portion** given the full prompt as context. Teacher forcing on the answer.
- **Evaluation**: Full autoregressive generation from "Student: " with **no teacher forcing**.
- **Result**: Model learns next-token prediction conditioned on full prompt + partial answer, but cannot initiate the response format from scratch.

### 4. Base Model Pre-training Incompatibility
- **Base checkpoint**: `character-cvc-assembly-v1` (character-level assembly task)
- **Base behavior**: Immediately outputs EOS (empty response) — learned that "Student: " → EOS
- **No exposure**: Base model never saw the four-field response format during pre-training.

### 5. Greedy Decoding Exacerbates Repetitive Loops
- **Mechanism**: `argmax` sampling with no temperature → model gets stuck in high-probability token loops (E/W/N/C/O bytes)
- **Evidence**: All outputs show repetitive byte patterns characteristic of greedy decoding on an undertrained model.

### 6. Seed Variation Not Meaningful
- **Observation**: All 5 seeds produce near-identical repetitive patterns per condition
- **Cause**: Seeds only affect initialization and row sampling order; training dynamics converge to same degenerate solution
- **Evidence**: `shared/11` through `shared/59` all show "EEWNNNN..." / "EWNNNN..." patterns

---

## Direct Evidence from Run

| Metric | Value |
|--------|-------|
| Composition accuracy (all pairs) | 0.0% |
| Composition malformed rate | 100% |
| S1/S2/S3 acquisition accuracy | 0.0% |
| Negative control accuracy | 0.0% (100% malformed) |
| Unfamiliar rejection rate | 0.0% |
| Training loss reduction (shared S1) | 11.2 → 5.2 (53% reduction) |
| Training examples seen per stage | ~49 (4,096 ÷ 83) |

---

## Minimal Corrective Action (If Justified)

**Option A: Abandon current protocol** — The evaluation protocol is fundamentally incompatible with the tokenizer and training budget. No amount of training steps can fix this without changing the tokenizer or protocol.

**Option B: Reduce protocol complexity** — Change expected response to a single token (e.g., "p"/"q"/"r"/"s" for answer, single token for recognition). But this changes the experiment design.

**Option C: Increase training budget massively** — Need ~1000× more supervised tokens (millions) for the model to learn the 83-token format. Not feasible with current compute.

**Option D: Use a compatible tokenizer** — Train a word-level tokenizer on the response format vocabulary. Requires re-training base model.

**Recommended**: **Option A — The current experiment is not scientifically interpretable for the intended hypothesis.** The generation failure is a measurement artifact, not evidence about sequential composition learning.

---

## Scientific Interpretability

**The current experiment is NOT scientifically interpretable for the intended hypothesis.**

- **What was measured**: The model's ability to generate a specific 83-token byte sequence under severe undertraining
- **What was intended**: Sequential acquisition (S1→S2→S3) and compositional generalization
- **Confound**: 100% malformed rate reflects **protocol-tokenizer-training budget mismatch**, not absence of learning
- **Loss reduction ≠ acquisition**: The model minimizes next-token loss on answer portions but cannot generalize to autoregressive generation of the format

---

## Recommendation: Smoke Test Before Full Run

**A small controlled smoke test MUST precede any full run.**

### Proposed Smoke Test
1. **Reduce response format** to single-token answers (e.g., answer token only, no four-field protocol)
2. **Use teacher-forced evaluation** (measure loss on answer windows, not generation)
3. **Verify** the model can learn S1/S2/S3 mappings with current budget
4. **Only if smoke test passes**: Consider protocol redesign with compatible tokenizer

### Alternative: Keep protocol, fix foundation
1. Train word-level tokenizer on response format + task vocabulary
2. Pre-train base model on synthetic data with four-field format
3. Increase training budget to ≥100K supervised tokens/stage
4. Use sampling (temperature > 0) instead of greedy decoding

---

## Conclusion

The generation failure is a **measurement artifact** caused by:
1. Byte-level tokenizer + word-level protocol mismatch
2. Training budget (~49 examples/stage) << format complexity (83 tokens)
3. Teacher-forcing training vs. autoregressive evaluation gap
4. Base model not pre-trained on response format

**No scientific conclusion about sequential composition can be drawn from this run.** The 100% malformed rate reflects experimental design flaws, not model inability to learn composition.

---

## Files Referenced
- Evidence: `evidence.json` (266 KB)
- Negative control examination: `negative_control_examination.json`
- Prerequisites: `report_assembly_prerequisites.json`
- Manifest: `manifest.json`
- Diagnostic scripts: `debug_tokenizer.py`, `debug_base_model.py`, `debug_training_effect.py`, `debug_training_loss.py`