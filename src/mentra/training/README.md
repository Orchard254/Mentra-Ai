# training subsystem

**Status:** active.  
**Responsibility:** Train the original native student from scratch and recover exact same-dataset optimizer state. **Required future:** teach NEW prerequisite lessons by continuing the same accepted student weights, then examine new abilities and all previous competencies. The current `trainer.py` rejects new data on resume; no implemented new-dataset lesson transition exists yet.

The first maintained implementation is `trainer.py`. Contract test: `tests/unit/test_training.py`.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create numbered, dated, temporary or task-specific module names. Domain code only; no network or file side effects at import time.

**Owner's learning contract:** [Mentra Academy](../../../docs/product/LEARNING_CONTRACT.md). Preserve the strict exact-resume behavior; add a distinct checkpoint-lineage-tracked new-lesson operation and negative tests for inadvertent weight reset, forgotten previous skills and unsafe promotion. Do not call optimizer resume alone continual learning.

**Readiness probe:** `readiness.py` trains the native student on one bounded, verified lesson and can inject a single declared training fault (no optimizer update, or permuted supervision) so that a failed run is distinguishable from a successful one. The held-out examination is never scored inside the training loop.

**Stage learner:** `academy.py` teaches one stage (one lesson) to the native student - either from a fresh initialization or from a continuing parent student - selects the checkpoint on the public validation split only, and records weight fingerprints, optimizer-step counts and the declared control modes (`trained`, `untrained`, `no_update`, `shuffled_labels`). It trains the student on a new lesson dataset; the public examination of that lesson is still opened only after training, by the caller.


**Native teacher-directed micro-updates:** `teacher_updates.py` adapts the existing V2 BPE/4096-token training path. It opens one session from the hash-verified accepted V2 checkpoint, validates each teacher target against the fixed lesson's authorized TRAIN document, and invokes `training.language.train` in bounded one-step segments. Subsequent segments recover the exact candidate checkpoint and AdamW state, so the model and optimizer continue rather than restarting. Each segment is an immutable unaccepted candidate checkpoint; the accepted ledger is read-only. The V2 trainer applies its declared 15% prior-lesson rehearsal and records target IDs, source IDs/hashes and update sequence. Final promotion still requires the separate retention/qualification review.
