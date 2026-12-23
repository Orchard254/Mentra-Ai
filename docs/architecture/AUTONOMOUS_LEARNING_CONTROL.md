# Autonomous learning control

Mentra continues to use one student, one tokenizer, one curriculum, one trainer and
one accepted-checkpoint lineage. The controller is part of the existing evaluation
and training responsibilities; it is not a second training pipeline.

## Recorded learning evidence

At each configured evaluation interval the shared trainer records:

- Training and DEVELOPMENT next-token loss and perplexity.
- Six phase-level DEVELOPMENT losses when the data is phase-annotated.
- Deterministic sampled per-domain losses, including sample row and document counts.
- The optimizer step, gradient norm, effective learning rate and controller action.
- Source, tokenizer, protocol, weight and engine fingerprints through the existing
  native checkpoint and run records.

Per-domain diagnostics use rows from the same deterministic sample as the overall
evaluation. Domains with no sampled rows are explicitly marked unsampled. A domain
is not ranked when it has fewer than two sampled rows. Phase/domain loss is a
diagnostic signal, not a direct reasoning-ability or mastery score.

## Diagnosis and bounded action

The controller classifies observed loss patterns as insufficient evidence, invalid
metrics, effective-learning signal, mixed progress, suspected underfitting,
overfitting risk, sustained overfitting, instability or a plateau.

Its permitted automatic actions are deliberately limited:

1. Continue using the locked optimizer and scheduled learning rate while the
   DEVELOPMENT result continues to improve.
2. When the DEVELOPMENT result plateaus while training still improves, reduce the
   learning-rate scale by one half. This adjustment can occur at most twice.
3. Stop on sustained overfitting or instability, or stop on a persistent
   underfitting/stall signal for data and optimization review.
4. Record all decisions and the next-lesson recommendation in learning-report.json.

The controller does not change model dimensions, tokenizer, optimizer family,
training data, data split, curriculum sequence or acceptance thresholds. It does
not create new lesson data. The owner retains control of authoring, factual review
and curriculum priorities.

## Recovery and candidate selection

Every evaluation checkpoint stores the complete controller state: best DEVELOPMENT
loss and step, selected step-checkpoint name, patience counter, learning-rate scale,
number of reductions, diagnosis and action history. Exact recovery restores this
state alongside optimizer, sampler and RNG state. It does not reset early-stopping
patience or repeat already completed optimizer steps.

The best checkpoint is selected only from trained steps (never the step-zero parent).
It is saved as candidate-best.pt. The latest step checkpoint and latest.json remain
the exact-recovery pointer. Re-finalizing the same completed run is idempotent and
cannot overwrite an incompatible candidate.

Candidate qualification uses the training and DEVELOPMENT metrics belonging to
the selected weights. The full chronological history is preserved separately in
training_loss_history; post-selection metrics are not substituted for metrics from
the selected checkpoint. Existing independent transfer, prior-skill retention,
source-hash and curriculum-ledger checks remain mandatory. Early stopping or a low
loss does not by itself establish mastery.

SEALED data remains diagnostic-only after candidate selection and is never used to
tune the controller or choose the candidate. The public final-response/inference
boundary for internal reasoning phases remains a separate requirement; this
controller does not by itself make intermediate reasoning private.


## Public six-phase response boundary

The public inference API applies a structural Phase 6-only gate for checkpoints
whose recorded curriculum exposure includes reasoning. It generates the complete
ordered trajectory within the model context, requires EOS and six non-empty phase
bodies, and returns only Phase 6. Malformed or truncated output fails closed.
Evaluation uses the same protected route, and continuation telemetry withholds
free-form samples for reasoning-exposed checkpoints.

This is an application/API boundary, not cryptographic isolation and not proof of
semantic correctness. Contract tests cover synthetic generated trajectories.
Verification with an actual trained reasoning checkpoint remains outstanding.
See `SIX_PHASE_REASONING_SPECIFICATION.md`.
