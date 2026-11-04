# Progress

## M0 — syntax split infrastructure (engineering only)

Status: completed. No model promotion, no measured learning, and no training were
performed. This milestone only prepares controlled research splits and a future
experimental protocol.

### Code added

- `mentra/syntax_splits.py`: deterministic canonical `make_syntax_splits` helper.
- `tests/test_syntax_splits.py`: unit tests.

No compatibility alias modules or alias function names are provided; the single
canonical API is `mentra.syntax_splits.make_syntax_splits`.

### Split properties

- Explicitly disjoint train and validation structure families.
- Exact disjoint actor and action tokens across train and validation splits.
- Reproducible generation for identical seeds.
- Invalid sizes, family sets, reserved final seed/family reservations, and
  context-overflow cases are rejected.
- Every prompt plus completion is checked against the trainer's 65-byte
  hard cap (`len(prompt + answer + "\\n")`), and may be made stricter by the
  model context window.
- Six synthetic syntax families are used; they are intentionally distinct from
  the V0.6 retained sentence template and post-hoc syntax audit cases.
- Only `train` and `val` are generated. A protected final family/seed is
  never generated or stored by this helper; it must be supplied and owned by
  the independent evaluator.
- Generated lexemes are disjoint only between the returned train and validation
  splits. Older V0.5/V0.6/copy/qa lexemes can be reused unless explicitly
  passed through `excluded_lexemes` or coordinated externally.
- Unit tests cover disjointness, counts, cross-family collisions, reproducibility,
  boundary/context cases, invalid inputs, excluded lexemes, and reservation
  validation.

### Security note

These separations are engineering controls. They improve hygiene and reproducibility,
but they do not by themselves establish that a protected final family or its
answers are secret, uncontaminated, or independently validated.

### Artifact and data state

Owner-supplied V0.1/V0.2/V0.3/V0.5/V0.6 checkpoints and reports exist from a
separate handoff archive and their file checksums matched the bundled manifest.
Their authenticity has not been independently established. The
`data/language_v0.2` corpus is still absent and no independent final benchmark
has been selected. No training, promotion, GitHub publication, or modification
of checkpoints/reports was performed by this milestone.

### Planned V0.7 pilot protocol (not yet run)

- Common V0.5-derived start state from the available owner-supplied research
  artifact, pending authenticity verification.
- Two same-budget arms: fixed syntax versus varied syntax.
- 300 steps, batch size 20, seed pilot with one seed.
- Identical training mixtures and evaluation cadence in both arms.
- Fresh structural and lexical splits.
- Validation-only checkpoint selection.
- Prespecified retention relative to the common start: QA and copy no more than
  10 percentage points below start; language loss increase no more than +0.15.
- Independently controlled, single-use final test.
- Per-source-sentence denominators and correlations.
- No promotion based on one seed.

### Exact next step

1. Reconcile the owner-supplied V0.1/V0.2/V0.3/V0.5/V0.6 checkpoints and
   reports, resolve the authenticity gap, restore or regenerate
   `data/language_v0.2`, and select an independently owned final family/seed
   and final benchmark.
2. Run the one-seed V0.7 fixed-versus-varied pilot using the validated split
   helper and record results without promoting any checkpoint.
3. Do not perform any model training until the checkpoint authenticity,
   missing corpus, and independent final-evaluation setup are verified.