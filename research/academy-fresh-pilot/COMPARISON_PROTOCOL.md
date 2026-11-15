# Balanced contrastive teaching versus fixed repetition

Registered design, 2026-11-16, before running either arm. Owner requested this
bounded comparison after the first fresh full-shape pilot failed transfer.

## Hypothesis

The TRAIN bank's persistent key/value associations allow shortcuts. Changing
which key holds a target and where the pair appears may teach input-conditioned
selection better than more repetitions of a fixed assignment.

## Shared starting state

Continue experimental candidate
`runs/fresh-academy-v2/candidate/step-00000300.pt`, file SHA-256
`2b4e449bd36b896ee31765eff6f1a13c7d0f25f181831c23e56c78f629ae00ca`.
This is a failed **development** candidate, not an accepted student.
Both arms inherit identical trained weights and the same frozen 4,096-token
tokenizer; neither silently resets neural weights or changes architecture.
The initial fresh root, candidate and historical accepted artifacts remain intact.

Reset AdamW explicitly for this new remediation lesson in both arms. Use the
existing native Session, 300 updates per arm, seed 42, eight new examples per
update, peak learning rate 0.0003, 2% warmup, cosine decay, answer/EOS-only labels.
Allow up to 600 seconds of training per arm. CPU only, no paid jobs or Colab.

## Fair control and interventions

From each of the 30 verified Academy TRAIN mappings, author both key queries
using only the stated TRAIN facts, producing 60 source-associated anchors.
Both arms receive these same target answers on the same shuffled-pass schedule.

- **Fixed repetition:** repeat the original key/value assignments and mapping order.
- **Contrastive:** cycle four variants for every anchor: original, value-swapped
  with the query changed to preserve its target, reversed pair presentation,
  and both swap and reversal.

For 300 updates x 8 examples, each of the 60 anchors appears 40 times, and every
contrast variant appears ten times per anchor. The repetition arm sees its fixed
variant 40 times. This varies TRAIN input exposure, not target-answer coverage.
Without shared both-query enrichment, merely adding previously unlabelled
answers to the contrastive arm would confound variation with answer coverage.
Consequently the control is **fixed-mapping repetition with matched answer
coverage**, not an exact replay of the first pilot's original 30-example protocol.

Both arms additionally rehearse the original 30 TRAIN exercises at 15% of total
supervised labels using the existing cumulative ceiling-quota convention. Last
replay examples may supervise only the required prefix of their answer/EOS labels.
The replay sampler and masks are identical between arms.

Check identical starting weight/tokenizer hashes, per-update answer-target
hashes, replay-target hashes, update counts and cumulative new/replay labels.
Input-token exposure, wall time and padded attention costs may differ; report
them separately rather than claiming equal total compute or efficiency.

## Evaluation and preregistered interpretation

Score the same 32 public, paired counterfactual diagnostics used in the first
pilot, **only after** the fixed training schedule. They never enter gradients.
These diagnostics are already observed and are not independent confirmation.
No protected examination is opened.

Measure prior TRAIN retention, fixed-mapping practice, diagnostic item accuracy,
fully correct query pairs, termination, raw generations and native weight changes.

Exploratory success requires **all**:

1. Contrastive diagnostic accuracy >=90%.
2. Fully correct diagnostic pairs >=90%.
3. Original TRAIN accuracy >=95%, with no more than five percentage points lost.
4. Diagnostic accuracy at least 12.5 points higher than fixed repetition.

Missing thresholds means no success claim, not proof of architectural
impossibility. A positive result is still only one paired seed on public,
correlated questions; neither arm is promoted. No grade completion, unseen-
vocabulary copying, cross-lesson retention, or general method superiority is implied.
The original lesson's example retention is measured here; multi-skill retention
remains a separate future test.

## Commands and evidence

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python scripts/compare_academy_mappings.py --parent-report runs/fresh-academy-v2/report.json --out runs/academy-balanced-comparison --steps 300 --batch-size 8 --seed 42 --max-seconds 600
python -m pytest tests/unit/test_academy_mapping_comparison.py -q
```

The script registers hashes and criteria in `contract.json` before baseline
scoring, then preserves raw baseline/arm reports, final native candidate
checkpoints and `comparison.json`. It refuses an existing output directory.
Exact recovery is not implemented by this diagnostic launcher; a failure must
remain recorded rather than being represented as a completed comparison.

## Local implementation verification

Executed before reporting the comparison outcome on Windows, Python 3.14.7,
Torch 2.15.0+cpu:

- Targeted comparison and fresh-pilot tests: **10 passed**. Includes real native
  updates in both arms, strict checkpoint restoration, parent-file preservation,
  contrast target verification, balanced schedule coverage, exact replay quotas
  and rejection of mismatched token/target schedules.
- Full local suite, `python -m pytest -q`: **342 passed, 3 skipped**, 206.48 seconds.
  All three skips require unavailable CUDA hardware.
- Focused Ruff checks and staged `git diff --cached --check`: passed.

These verify implementation, not learning or grade mastery.
