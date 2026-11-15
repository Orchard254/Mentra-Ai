# V2 architecture/compatibility PR A — local validation

2026-11-15. Implements issue #144 PR A under issue #143. No neural training,
canonical V2 checkpoint, tokenizer fitting or model implementation in this PR.

## Tested revision and environment

- Parent: `110893690e48039045f138b5e3cf448e0dbc3f33` (main at clone time).
- Tested local commit: `f75637cf1be56b9df05d6279544ddd82b2fafcea`.
- Published source commit: `a32613c39cd640a5443b199ec5a7518645dbb0da`.
- Identical local and published Git tree: `76479d5550c857d285b8bc23179ffce17065d1a2`.
  The connector recreated the commit metadata; file bytes are identical.
- Evidence-only follow-up adds this report and logs; source/test bytes unchanged.
- Linux CPU, Python 3.12.14, PyTorch 2.15.0+cpu, CUDA unavailable.
- Windows CPU execution is **not verified** here. No hosted CI pass is asserted;
  owner reports Actions credits exhausted. Independent review remains required.
- `evidence/dependencies.txt` records installed versions. An isolated local venv
  reuses installed CPU dependencies through a local `.pth`; package imports were
  verified to resolve to this checkout. No runtime/dependency changes committed.
- Initial unconstrained `python -m pip install -e '.[dev]'` began resolving CUDA
  dependencies and was interrupted (exit 130). Instead used installed CPU Torch
  and `.venv/bin/python -m pip install --no-deps --no-build-isolation -e '.[dev]'`
  (exit 0). No paid resource or GPU training was used.

## Commands and results

Commands run from the repository root. `PYTHONPATH=src` selects this checkout;
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` bounds the test CPU thread count.

| Command | Exit | Evidence/result |
|---|---|---|
| `PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q` | 0 | `evidence/pytest.log`: 172 passed, 1 warning, 15.47 seconds on committed source tree |
| `PYTHONPATH=src .venv/bin/mentra doctor` | 0 | `evidence/doctor.log`: real native gradient update; V1 runtime diagnostic only |
| `PYTHONPATH=src .venv/bin/python -m build --no-isolation` | 0 | `evidence/build.log`: sdist and wheel built |
| `.venv/bin/python -m ruff check tests/architecture/test_v1_preservation.py` | 0 | `evidence/lint.log`: all checks passed |
| `git diff --check` | 0 | No whitespace errors |

Torch warns that NumPy is absent; native tensor-based tests still pass. The build
reports existing setuptools license-table deprecation; no packaging change is
included. Wheel/sdist are temporary build outputs, not committed deliverables.

## Preservation, limits and review gate

`architecture/v1-preservation.json` pins 174 existing tracked text files at the
parent revision, including original model/tokenizer/lesson/checkpoint source and
all 134 existing research files. Text hashes normalize CRLF to LF. Negative tests
verify changed/missing evidence fails. Tests verify the F1 manifest and accepted
artifact/weight digests; the external `.pt` binary is not present in this clone,
and was neither loaded nor restored. No accepted checkpoint was modified.
Existing architecture/unit/integration tests all pass. No evidence contents were
used for V2 data selection or tokenizer fitting. PRs #139–#142 were not merged.

PR A records the locked architecture, domain/file compatibility map and proposed
separate V2 early-language-exposure amendment. Per issue #144, **owner/maintainer
review must precede B1/B2 implementation**. Per issue #143, that curriculum
amendment requires review; the legacy learning contract remains unchanged. No
G00 or Academy advancement is claimed. Next bounded PR after review: B1 byte-BPE
implementation/tests, then B2 native model/tests, then issues #145–#148 in order.
No paid jobs, APIs, cloud deployment, pretrained weights or private-data upload.

Rollback: revert this PR's additions/documentation pointers. Existing runtime and
checkpoint bytes remain unchanged. Retain the archived research branches.
