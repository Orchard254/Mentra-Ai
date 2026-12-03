# Sequential Composition Smoke Test Report

**Branch**: `experiment/sequential-learned-composition` @ `dbb8339f`  
**Date**: 2026-12-03  
**Protocol**: Single-token answer (simplified from 4-field format)  
**Tokenizer**: ByteBPE (character-cvc-assembly-v1, vocab=4096)  
**Base checkpoint**: `output/character-cvc-assembly-v1/seed-42/step-00000720.pt` (4,458,752 params)  
**Training budget**: 4 steps × 256 tokens = 1,024 supervised tokens/stage  
**Total supervised**: 3,072 tokens/run  

---

## Executive Summary

| Completion Gate | Result | Evidence |
|-----------------|--------|----------|
| 1. Base model generates valid answers | ❌ **NO** | All 12 base generations empty (immediate EOS) |
| 2. S1 can be learned | ⚠️ **PARTIAL** | Loss drops ~3.0, but generates wrong tokens (q→p, p→q) |
| 3. S2 can be learned | ❌ **NO** | Loss drops ~0.8-1.0, 75-100% malformed (empty or wrong) |
| 4. S3 can be learned | ❌ **NO** | Loss drops ~2.7, but generates only 'E' (token 73) |
| 5. Skills survive subsequent stages | ❌ **NO** | Retention accuracy 0% across all conditions |
| 6. Generalization to held-out | ❌ **NO** | 0% held-out accuracy in all cases |

---

## Smoke Test Configurations Run

| Condition | Seed | Trainable Params | Steps | Token Budget | Runtime |
|-----------|------|-----------------|-------|--------------|---------|
| shared | 11 | 4,458,752 | 4 | 256 | 124s |
| shared | 23 | 4,458,752 | 4 | 256 | 160s |
| shared-replay | 11 | 4,458,752 | 4 | 256 | 187s |
| shared-small | 11 | 8,192 | 4 | 256 | 106s |
| stable-adaptive | 11 | 8,192 | 4 | 256 | 77s |

All runs: 4 stages × 4 steps × 256 tokens = 1,024 supervised tokens/stage, 3,072 total.

---

## Key Findings

### 1. Base Model Generation (Before Training)
- **All 12 base generations per run**: Empty output (immediate EOS)
- **Malformed rate**: 100%
- **Accuracy**: 0%
- The base model has learned that "Student: " → EOS during pre-training.

### 2. S1 (Identity→Attribute Binding)
| Condition | Loss Reduction | Held-out Acc | Malformed Rate | Generated Tokens |
|-----------|---------------|--------------|----------------|------------------|
| shared/11 | 8.10 → 5.15 (-2.95) | 0% | 0% | q→p, p→q, p→r |
| shared/23 | 8.10 → 5.18 (-2.91) | 0% | 0% | q→p, p→q, p→r |
| shared-replay/11 | 8.10 → 5.15 (-2.95) | 0% | 0% | q→p, p→q, p→r |
| shared-small/11 | 8.10 → 7.82 (-0.28) | 0% | 100% | (empty) |
| stable-adaptive/11 | 8.10 → 8.07 (-0.03) | 0% | 100% | (empty) |

**Finding**: Full-capacity models (`shared`, `shared-replay`) reduce loss substantially but learn **wrong mappings** (systematically predicts 'q' for 'p', 'p' for 'q/r/s'). Constrained models (`shared-small`, `stable-adaptive`) show minimal loss reduction and no valid generation.

### 3. S2 (Transformation T)
| Condition | Loss Reduction | Held-out Acc | Malformed Rate | Generated Tokens |
|-----------|---------------|--------------|----------------|------------------|
| shared/11 | 5.19 → 4.23 (-0.95) | 0% | 75% | (empty), p→s |
| shared/23 | 5.22 → 4.45 (-0.77) | 0% | 100% | (empty) |
| shared-replay/11 | 5.19 → 4.28 (-0.91) | 0% | 75% | (empty), p→s |
| shared-small/11 | 8.00 → 7.70 (-0.30) | 0% | 100% | (empty) |
| stable-adaptive/11 | 8.25 → 8.18 (-0.07) | 0% | 100% | (empty) |

**Finding**: Full-capacity models reduce loss but **75-100% malformed** (empty or wrong token). The model fails to learn T(x) = next attribute in cycle.

### 4. S3 (Equality Relation)
| Condition | Loss Reduction | Held-out Acc | Malformed Rate | Generated Tokens |
|-----------|---------------|--------------|----------------|------------------|
| shared/11 | 6.45 → 3.75 (-2.71) | 0% | 0% | 'E' (token 73) for all |
| shared/23 | 6.59 → 3.75 (-2.84) | 0% | 0% | 'E' for all |
| shared-replay/11 | 6.45 → 3.73 (-2.71) | 0% | 0% | 'E' for all |
| shared-small/11 | 8.90 → 8.64 (-0.26) | 0% | 100% | (empty) |
| stable-adaptive/11 | 9.25 → 9.11 (-0.13) | 0% | 100% | (empty) |

**Finding**: Full-capacity models strongly reduce loss but **collapse to single token 'E' (73)** for both SAME and DIFFERENT targets. Not learning the relation.

### 5. Retention (Skills Surviving Subsequent Stages)
| Condition | S1→S2 Retention Acc | S1→S3 Retention Acc | S2→S3 Retention Acc |
|-----------|---------------------|---------------------|---------------------|
| shared/11 | 0% | 0% | 0% |
| shared/23 | 0% | 0% | 0% |
| shared-replay/11 | 0% | 0% | 0% |
| shared-small/11 | 0% | 0% | 0% |
| stable-adaptive/11 | 0% | 0% | 0% |

**Finding**: **Zero retention accuracy** across all conditions. Earlier skills do not survive subsequent training.

### 6. Generalization to Held-Out
- **All conditions, all seeds**: 0% held-out accuracy for all stages
- Model does not generalize to unseen templates/contexts

---

## Generated Token Analysis

| Target | Token ID | Token | Meaning |
|--------|----------|-------|---------|
| p/q/r/s | 116/117 | 'p'/'q' | Attribute tokens (S1/S2) |
| SAME/DIFFERENT | 73 | 'E' | Single token collapse |
| (empty) | 2 | EOS | Immediate stop |

**Pattern**: Full-capacity models learn to emit *some* attribute token but wrong mapping. For S3, complete mode collapse to 'E'.

---

## Root Cause Summary

1. **Base model outputs EOS immediately** — pre-trained on character data, not response format
2. **Token budget insufficient** — 256 tokens/step × 4 steps = 1,024 tokens/stage ≈ 12 training examples
3. **Byte-level BPE tokenizer** — No semantic tokens for attributes/relations; model must emit exact byte sequences
4. **Teacher-forcing vs. autoregressive gap** — Training minimizes next-token loss given full context; generation from scratch fails
5. **Mode collapse** — S3 learns to emit single high-frequency token ('E') for all targets

---

## Conclusion

| Completion Gate | Verdict |
|-----------------|---------|
| Base model generates valid answers | ❌ NO |
| S1 can be learned | ⚠️ PARTIAL (loss drops, wrong mappings) |
| S2 can be learned | ❌ NO (high malformed, no correct) |
| S3 can be learned | ❌ NO (mode collapse to 'E') |
| Skills survive stages | ❌ NO (0% retention) |
| Generalizes held-out | ❌ NO (0% accuracy) |

**The smoke test FAILS all completion gates.** The fundamental issues identified in the diagnostic report persist even with simplified single-token protocol:

1. Training budget (~12 examples/stage) << task complexity
2. Byte-level tokenizer incompatible with structured answer format
3. Teacher-forcing training doesn't transfer to autoregressive generation
4. Base model not pre-trained on any answer-generating behavior

**Recommendation**: Do NOT proceed to full experiment. Required fixes:
- Pre-train base model on single-token answer format
- Increase training budget by 100-1000×
- Use word-level tokenizer with semantic tokens for attributes/relations
- Consider teacher-forced evaluation only (no autoregressive generation)

---

## Evidence Files

All results in `output/sequential-smoke-test/`:
- `smoke-shared-11-20261203T215126Z-ed3a9f385e73/results.json`
- `smoke-shared-23-20261203T220218Z-58440d794f78/results.json`
- `smoke-shared-replay-11-20261203T215710Z-ea4a943b2de2/results.json`
- `smoke-shared-small-11-20261203T215758Z-17dccab50a41/results.json`
- `smoke-stable-adaptive-11-20261203T215926Z-30034bdb7ece/results.json`

Implementation: `scripts/sequential_smoke_test.py`