# Sequential Composition Experiment — Phase-1 Evidence

**Run ID**: `20261203T203328Z-a728bf49d2b4`
**Date**: 2026-12-03
**Branch**: `experiment/sequential-learned-composition`
**HEAD**: `7437c3af7c3e2d25bbcf05ceec59995d20625551`

## Configuration
- **Conditions**: `shared`, `shared-replay`, `shared-small`, `stable-adaptive`
- **Seeds**: `11, 23, 37, 41, 59` (5 fixed paired seeds)
- **Stages**: S1 → S2 → S3
- **Steps per stage**: 8
- **Token budget per stage**: 512
- **Sequence length**: 512
- **Learning rate**: 2e-4
- **Max generated tokens**: 96
- **Per-stage training examples**: 8
- **Per-stage evaluation examples**: 4
- **Composition examples**: 8
- **Calibration examples**: 4
- **Negative controls per pair**: 16

## Results Summary
- **Total pairs executed**: 20 (4 conditions × 5 seeds)
- **Supervised tokens per pair**: 12,288 (measured, comparable across all pairs)
- **Total supervised tokens**: 245,760
- **Runtime**: 1,624.9 seconds (~27 minutes wall-clock)
- **Protected artifacts unchanged**: ✅ (checkpoint, tokenizer, ledger verified)
- **Leakage clear**: ✅
- **Negative-control gate**: UNADJUDICATED (requires human review)

## Evidence Files
- `evidence.json` — Complete raw per-condition/seed evidence (272 KB)
- `negative_control_examination.json` — Measured negative-control results from all 20 pairs
- `report_assembly_prerequisites.json` — Prerequisites checklist (all 14 checks pass)
- `manifest.json` — Execution manifest with hashes and provenance

## Key Measurements

### Negative Controls (Genuine Measured Values)
- **All 20 pairs**: 100% malformed rate across 320 total negative controls (16 per pair)
- **Accuracy**: 0.0% across all pairs
- **Abstention**: 0.0% across all pairs
- Raw `StrictEval` results preserved in `evidence.json` under `negative_control_raw`

### Acquisition & Retention
- **shared/shared-replay**: Strong loss reduction (~5.9 to 0.8), but 0% accuracy (100% malformed)
- **shared-small**: Weak loss reduction (~0.5), 0% accuracy
- **stable-adaptive**: Very weak loss reduction (~0.1-0.7), 0% accuracy
- Retention macro-averaged loss changes (candidate - reference) all negative (improved)

### Composition & Unfamiliar Rejection
- **Composition accuracy**: 0% across all pairs (100% malformed)
- **Unfamiliar rejection rate**: 0% across all pairs

### Token Accounting
- Measured == nominal enforced by `train_condition_accounted`
- Replay fraction 15% achieved at S2/S3 for `shared-replay`
- All 20 pairs: 12,288 supervised tokens each

## Output Hashes (SHA-256)
- `evidence.json`: `8aff3627fdf3e77bd3c138228442626b8f207018d66287397a94e6a0322f45fd`
- `negative_control_examination.json`: `ce24a572e8777678a180e65c2788d2dff1785b9d717dd7c825d54b10df6beb83`
- `report_assembly_prerequisites.json`: `a80282d80fa398ede207dc95329dfeb7020a1f47de18bb46f95b374ca0f79899`
- `manifest.json`: `242e77d94cee414a450b99815747afe74b1c93c6444f71c1eea1dfbd01ecbc44`

## Checkpoint Integrity
- Checkpoint SHA-256: `3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248` ✅
- Weights SHA-256: `cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4` ✅
- Tokenizer SHA-256: `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad` ✅
- Accepted ledger SHA-256: `a19d2e23699d1feb549e01780e81726cfebf5fe2c1e4ce19dd61383ad49df399` ✅

## Status
- **Scientifically accepted**: ❌ (research-only, exploratory)
- **Final classification**: NOT FINALIZED
- **Negative-control gate**: UNADJUDICATED
- **Report assembly ready**: ✅ (prerequisites pass, but final classification requires human review of negative controls)

## Tests
- 17 Phase-1 execution tests: ✅ PASS
- 54 sequential/compositional regression tests: ✅ PASS