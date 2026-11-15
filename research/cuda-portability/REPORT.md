# #166 — CPU verified; actual GPU evidence pending

Implementation source pin `89bb2c5c967a29c1e8113c63ca56b7a3343a29e0`, main base
`09edca2d18696e4eb86cbbc6e220f8569ea4113b`. The notebook installs that exact source
pin, never moving main. Later changes in this PR add notebook/tests/evidence only.

Linux/Python3.12.14/Torch2.15.0+cpu. Full local suite **240 passed, 1 CUDA test
skipped**; doctor, sdist/wheel build and focused Ruff pass. Logs attached. Existing
NumPy-not-installed warning is nonfatal. No hosted CI ran. CUDA device count0,
`nvidia-smi` unavailable; Colab page shows Sign in, no authenticated GPU session.
**CUDA execution/parity, Drive-mounted durability and a Colab run are UNVERIFIED.**
Local directory snapshot tests do not prove Google Drive/FUSE behavior. Hold GPU
acceptance until the notebook's actual hardware/tests/continuity receipts exist.

CPU candidate-only portability trial loaded exact accepted sentences checkpoint
(file SHA deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101,
weights91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835),
performed2updates×128labels with15%rehearsal and saved verified snapshots.
The resulting trial weights are NOT accepted. Frozen tokenizer logical SHA
317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8.
The original checkpoint/backup/tokenizer and accepted pointer remain unchanged.
No trained binaries are published. Actual source device, gradient, target, AdamW
moment/counter placement and time are in cpu-continuity-trial.json.

## Reproduce

```bash
python -m pip install -e '.[dev]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m mentra doctor
python -m build --no-isolation
python -m ruff check $(git diff --name-only 09edca2d -- '*.py')
python -m mentra v2 --device cpu probe
python -m mentra v2 --device cuda probe
```

The last command must fail usefully on a CPU-only runtime; it must not fall back.
Open notebooks/mentra_v2_colab.ipynb on a free GPU runtime, authorize private Drive,
and provide a verified COPY of the original backup. It runs CUDA-specific tests
and candidate-only accepted-parent continuity, recording read-back snapshots,
GPU memory, environment and hashes to a private unique Drive folder. A two-step
hardware trial is not an Academy lesson/mastery experiment. Notebook inputs/outputs
are intentionally empty in Git; private weights are never notebook attachments.

## Risk and rollback

Exact same-run recovery now requires an execution receipt plus engine identity.
Older saved checkpoints remain weight-portable but cannot claim exact replay with
a changed engine. Declared new-lesson continuation resets optimizer and preserves
exact parent weights. CUDA math kernels/FP32 are conservative, not optimized AMP.
GPU tests are hardware-gated and inspect real placement/updates; they are not mocks.

Drive/FUSE failures can leave incomplete copies. Recovery verifies bytes and receipt
and refuses old destinations; no atomic remote-filesystem guarantee or automatic
promotion. No paid compute or credential changes. Revert source PR for code rollback;
keep accepted binaries and negative evidence unchanged. This is G01/G02 engineering,
not F1/K0 or G04/G05/G08 graduation. See ADR0010 and tasks166/167.
