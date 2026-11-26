# Auxiliary subject-to-chain binding — 3-seed result (2026-11-26)

**Verdict: FAILED. 0/3 correct-label seeds and 0/3 control seeds passed the fixed gates.**
No promotion. The accepted student remains `c91a3c2d…`.

## Design actually run

- Masked retrieval auxiliary example per binding row: passage + `Subject: <subject>` + `Chain: <family>`.
- Only the superfamily answer tokens and end marker supervised.
- Total loss = main answer-masked next-token CE + `0.5 ×` auxiliary CE.
- Full preregistered training composition: 720 binding query rows, 3,000 abstention rows,
  plain/broken rows, prior-lesson rehearsal, and parent retention records.
- Seeds: `27182, 314159, 271831`; 900 steps; matched random-label control.
- Fixed exam vocabularies disjoint from every training vocabulary.
- Candidate provenance bound to arm fingerprints; both arms verified identical configuration
  except label mapping.

## Correct-label arm

| Seed | Held | Yes recall | No recall | Sanity | Sealed | Condition min | Letter Δ | Prior retention | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 27182 | 0.4062 | 0.6875 | 0.125 | 0.2812 | 0.4062 | 0.0 | +0.1539 | FAIL (threehop_broken 0.85) | NO |
| 314159 | 0.5312 | 0.5625 | 0.5 | 0.4375 | 0.4688 | 0.0 | +0.1043 | FAIL (threehop_broken 0.6875) | NO |
| 271831 | 0.375 | 0.625 | 0.125 | 0.4688 | 0.5312 | 0.0 | +0.0432 | FAIL (threehop_broken 0.575) | NO |

Parent held baseline: `0.2188`. Parent letter loss: `4.9433`. Letter retention passed all seeds;
every other fixed gate failed.

## Random-label control arm

| Seed | Held | Yes recall | No recall | Sanity | Sealed | Condition min | Letter Δ | Prior retention | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 27182 | 0.5312 | 0.375 | 0.6875 | 0.4688 | 0.4375 | 0.0 | +0.0531 | PASS | NO |
| 314159 | 0.5625 | 0.375 | 0.75 | 0.3125 | 0.5312 | 0.0 | +0.0476 | FAIL (threehop_broken 0.6875) | NO |
| 271831 | 0.375 | 0.5625 | 0.1875 | 0.5 | 0.5 | 0.0 | +0.0823 | FAIL (threehop_broken 0.6875) | NO |

## Paired adjudication

- Correct-arm mean held accuracy: `0.4375`
- Control mean held accuracy: `0.4896`
- Correct-arm wins over paired control: `0 / 3`
- `correct_supports_mechanism = false`

The correct subject-to-chain supervision did **not** outperform the deterministic label-permutation
control. The extra supervision signal alone did not create the binding capability, and the correct
relationship labels did not cause a measurable advantage.

## Interpretation

This is a decisive failure of this specific auxiliary objective and implementation under the
unchanged gates. It is not evidence that the broader relationship-binding hypothesis is false in
all possible forms; it is evidence that this training-policy change did not produce the tested
capability. No gate was widened. No result was retracted or rewritten. The accepted lineage and
its research history remain intact.
