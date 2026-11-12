# Bounded foundation training, G01 preparation

Owner authorization: current conversation, 2026-11-12, implement and train procedurally.
Base source commit: e0b7a4b566b3f93753e1aafe6e4cec844e99f31f.

Before execution: engine → copy_symbol → copy_sequence → same. One native student,
seed 42, data seed 1701, original 2-layer architecture, d_model 64, 4 heads,
context 32, AdamW lr .001, batch 32, CPU 2 threads. Cap 1200 steps per lesson,
check public validation each 100 steps. Stop early on validation and previous
validation thresholds. Save the best validation candidate, examine it once.
No exam-driven retries or threshold changes. Failure stops the sequence.

First two stages require 100% seen-example reproduction and are engineering checks.
Copy_sequence requires ≥95% exact terminated responses on 256 withheld sequences.
SAME requires ≥95% for EACH class on 128 balanced examples whose two-character
operands are disjoint from teaching and validation operands. Byte symbols are
familiar; no claim of transfer to unfamiliar bytes or longer lengths.
Retention must satisfy previous thresholds and lose no more than 5 percentage
points relative to its previous boundary exam. Earlier exams are queried again
at boundaries for retention and reported as reused, not fresh independent exams.
Final data are generated deterministically and withheld from optimization and
selection, but are not externally sealed or independently authored.

New lessons load the previous development-passing checkpoint with matching weight
fingerprint. Optimizer reset at each boundary is explicit. 25% of batch slots
are prior labeled practice (uniform over previously completed lessons). Count
all old and new examples and answer tokens. This is replay-assisted retention.
Frozen original model/tokenizer; no architecture replacement. No paid services.

Baselines: untrained/current-parent public validation; constant-label controls
for balanced SAME. No efficiency claim without matched scratch learning controls.
All checkpoints remain candidates pending independent review; procedural advance
is development-only, not official Academy promotion or K0 graduation.

Tests: oracle/split integrity, answer masking, newline exactness, true optimizer
updates, checkpoint lineage and fail-closed progression. Full existing suite,
doctor, build, and bounded actual training. Preserve negative findings.

Post-run engineering correction: the first run stored selected training loss in
the native best_val_loss compatibility field. Correct this to measured public
validation answer loss. Perform one identical-protocol reproduction, with no
changed data, seeds, thresholds or training settings. Preserve both runs and
count both costs. Compare exact selected weight fingerprints at every boundary;
repeated exams are reproducibility checks, not additional independent evidence.
