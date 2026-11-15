# E-BLANK-001 implementation verification, before canonical experiment

2026-11-15. Issue172 supersedes unrun E-FEEDBACK-001. Base: GPU/Colab source
PR171 at a8de5523fcc1545981437ff77129db0befe4c917. No PR168/169 records ingested.
Existing architecture/accepted weights/frozen tokenizer and V1 evidence unchanged.

Linux/Python3.12.14/Torch2.15.0+cpu: **244 passed,1 actual-CUDA test skipped**.
Native doctor, sdist/wheel build and focused Ruff pass; full logs attached. No
hosted CI ran. No NVIDIA GPU is available; Colab requires sign-in. CPU engineering
verification and disposable smoke lineages do not demonstrate canonical learning.

New real-neural tests verify answer+EOS target shifts, sparse target quotas,
ignored teacher/prompt labels, gradients, same-student masked continuation,
exact optimizer/RNG recovery across curriculum boundaries, floor15%rehearsal,
three real control/candidate updates and TRAIN prerequisite rollback. Teacher
reconstruction is a source verifier; generation remains the unedited neural model.
The smoke fixture shortens teacher prose to fit its explicitly disposable tokenizer;
the canonical protocol separately verifies complete feedback contexts fit unchanged
model context before training. No fixture is the accepted student.

Commands: python -m pip install -e '.[dev]'; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q; python -m mentra doctor; python -m build --no-isolation;
python -m ruff check (changed Python sources and tests). Use `mentra v2
blank-diagnose --help` and `mentra v2 blank-run --help` for explicit boundaries.

This PR contains engine/source-verifier/evaluation/controller code and tests.
A separate protocol PR will contain original TRAIN sources, actual parent TRAIN
observations, frozen explanation documents and preregistered heldout criteria.
No canonical update or heldout score has been produced at this publication point.

Rollback: revert this PR and retain accepted binaries. Default next-token/V1 APIs
remain intact; new answer-only operation requires existing student weights and
never silently initializes a student. Exact recovery requires identical code,
objective, level schedule, sources, tokenizer, optimizer and environment. A failed
TRAIN readiness gate prevents later levels; all arms stop at the same token/step
boundary. Final Academy acceptance additionally retains native train/DEV loss and
old-stage retention requirements. See ADR0011; supervisor owns merging.
