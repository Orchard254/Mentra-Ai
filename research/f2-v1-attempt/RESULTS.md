# F2-01 attempt on V1 architecture — shortcut learning, not rule learning

2026-11-16. Continued accepted F1/CODE-20261112 checkpoint on V1 architecture
(vocab=256, context=32, 2 layers, 64 d_model, ~88K params).

## Training configuration

- 26 F2-01 train items (COPY X → X, single symbols)
- 8 public diagnostic items (same format, novel symbols)
- 200 optimizer steps, batch 8, fresh AdamW continuation
- 0% F1 items fit 32-token context → no rehearsal possible

## Results

| Metric | Value |
|---|---:|
| F2-01 train accuracy | 0/26 (0%) |
| F2-01 diagnostic accuracy | 0/8 (0%) |
| Training loss (start→end) | 2.07 → 0.47 |
| F1 retention | N/A (no items fit context) |

## Observed behavior

The model outputs `'C' + EOS` for every example — the first letter of the prompt word "COPY". This is a **shortcut**, not rule learning:

- Prompt: `COPY H` → Target: `H` → Model: `C` + EOS
- Prompt: `COPY p` → Target: `p` → Model: `C` + EOS
- All 26 train + 8 diagnostic items produce `'C'`

Training loss decreased (2.07 → 0.47) because predicting `'C'` + EOS is a strong statistical shortcut given the prompt always starts with "COPY". The model did not learn to copy the requested symbol.

## Why V1 fails F2

1. **Capacity**: 88K parameters, 2 layers, 32-token context is too small for exact multi-token copying with verbose prompts.
2. **Shortcut dominance**: "COPY" → 'C' is a trivial pattern that minimizes loss faster than learning the copy rule.
3. **No rehearsal**: F1 items don't fit context, so no prior-skill retention was possible or measured.
4. **Data scale**: 26 examples, 200 steps is insufficient for rule extraction at this capacity.

## Conclusion

F2 copying **cannot be qualified on V1 architecture**. The curriculum contract requires F1 → F2 → F3 → F4 → K0, and V2 needs its own F1 qualification before F2.

The accepted V1 F1 checkpoint remains valid for its qualified scope (F1/CODE mapping). F2 requires V2 architecture with 1024 context, 6 layers, 384 d_model, 12M params.

## Artifacts

- Contract: `runs/f2-qualification/contract.json`
- Report: `runs/f2-qualification/report.json`
- Candidate checkpoint: `runs/f2-qualification/candidate/step-00000200.pt`

All preserved. V1 F1 checkpoint unchanged.