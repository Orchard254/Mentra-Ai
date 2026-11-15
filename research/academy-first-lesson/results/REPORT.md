# ARTICLES-001: controlled Academy experiment rejected

2026-11-15. No demonstrated article learning. The single preregistered run completed
from published controller commit `408d67872f78835748599d38ef6eb6d4e36dfa3d`,
tree `b727ebf86caa715f9251d6bf73a0a1575f0296e3`. Neither arm reset the student.
No hosted CI ran. No accepted weights, frozen tokenizer, V1/F1 or prior evidence changed.

## Measurements

| Measure | Accepted parent | Article teaching | Unrelated teaching |
| --- | ---: | ---: | ---: |
| Unseen first-answer accuracy | 0/32 | 0/32 | 0/32 |
| Full-response exact accuracy | 0/32 | 0/32 | 0/32 |
| Model-likelihood choice accuracy | 16/32 | 16/32 | 16/32 |
| Public stage-development next-token loss | 8.189890 | 6.577309 | 6.509592 |
| Old letters-development loss | 7.998841 | 7.211769 | 7.184712 |
| Old sentences-development loss | 8.079452 | 7.442716 | 7.597932 |

Teaching loss fell 8.272083→1.671511; unrelated teaching loss fell
8.366734→1.369499. Lower predictive losses did not establish the target skill.
Choice scoring selected a on all balanced questions: a constant answer also scores
16/32. There was no skill-specific gain. The old-stage loss gates passed, but no
previously certified grammatical abilities existed to establish behavioral retention.
Legacy raw continuations are preserved in raw/report.json, without a mastery claim.

The gate rejected the candidate for insufficient unseen accuracy, improvement,
control margin and choice accuracy. The accepted ledger digest stayed
`c05886185b9fa6d67b54e74f5276d98c838f23193a0adfd4ca2afcb86520deb7`.
No exam-driven correction or second attempt was performed.

## Actual unseen outputs

Each complete prompt was `1. Question: Choose a or an: ___ NOUN.\n   Worked answer:`.
Below are exact decoded continuations represented as JSON strings, including newlines.
The reports contain every prompt, reference, raw token ID, output and score.

| Noun | Reference | Parent | Article candidate | Unrelated control |
| --- | --- | --- | --- | --- |
| drum | a | `""` | `"\n  Worked answ"` | `"\n  Worked ans"` |
| apricot | an | `""` | `"\n  Worked answ"` | `"\n  Worked ans"` |
| basket | a | `""` | `"\n  Worked answ"` | `"\n  Worked ans"` |
| envelope | an | `""` | `"\n  Worked answ"` | `"\n\n1. Question"` |

The parent emitted EOS; teaching produced partial lesson headings instead of
answers. Eight-token greedy generation was fixed before scoring. This output is
not edited into a/an. TRAIN-practice observations also failed to produce the
authored answers (see practice-before/after). This points to a response-format
readiness limitation, without isolating its cause or proving the architecture
cannot learn. A future protocol should establish TRAIN-only practice readiness
before a separately authored, untouched confirmation examination.

## Protocol and lineage

The protocol in ../protocol was published in PR #163 before baseline scoring.
The primary thresholds were ≥75% unseen accuracy, ≥25-point gain and ≥12.5-point
margin over equal-budget unrelated teaching, plus ≥75% likelihood-choice accuracy.
Native train/development loss and ≤0.25-nat old-stage degradation gates also applied.
The authored examination was never used for gradients, lesson selection or recovery.
Full prompts were absent from prior/current TRAIN text and tokenizer pieces;
familiar words/task structure can recur. This public diagnostic is not independently
sealed, and 32 examples/one seed cannot establish broad understanding.

Accepted lineage: original V2 root → `V2/sentences-001` → two independent,
experimental continuations (article candidate and unrelated control). Parent file
SHA `deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`;
parent weights `91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835`.
Both arms inherited that exact weight digest. Candidate file SHA
`2ea9301c35826d8c2c7f2be64cf55ec2166ffb304b4179e37cce005f078f27eb`;
candidate weights `d44636b12c0cabe7703908d3b0de116ab708cff1517e821708bfb21a7d0b0e32`.
Control digests and original-backup SHA are in preservation-audit.json.
Frozen tokenizer logical SHA
`317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8`.

Each arm used 128 updates ×128 labels: 13,927 new +2,457 old rehearsal labels,
16,384 total. Candidate cumulative labels=21,504 including the parent's 5,120.
The two arms added 32,768 presentations, not a compute-efficiency comparison.
Training wall times: 51.971s candidate, 54.039s control; full command 146.919s.
This excludes data authoring and historical research costs. Native 12,194,688-parameter
architecture, optimizer and frozen tokenizer were preserved.

Private artifact [Mentra_Academy_ARTICLES_001_2026-11-15.zip](https://chatgpt.com/library?file_id=libfile_94bec33fbac88191aac0f89e08011e6e&account_id=personal) contains both experimental
checkpoint binaries and raw reports, marked REJECTED. It is separate from the
unchanged original development backup. Size269,562,586 bytes; SHA
`370cba26b3d7eeb15a062f18acd767431c3c585a35b6d427f7b2ad6090641615`.
Git contains reports and checkpoint references, not trained binaries.

## Local verification and reproduction

Fresh full checkout at published controller commit: **235 passed**, doctor passed
with a real disposable gradient update, wheel/sdist builds passed, focused Ruff
passed, all216 source records compared exactly to immutable Git source blobs.
Logs are alongside this report. Existing NumPy-not-installed runtime warning and
setuptools license deprecation were nonfatal; no hosted CI claim.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
OMP_NUM_THREADS=1 .venv/bin/mentra doctor
.venv/bin/python -m build --no-isolation
.venv/bin/python -m ruff check src/mentra/data/academy.py src/mentra/curriculum/academy.py src/mentra/curriculum/planner.py src/mentra/evaluation/academy.py src/mentra/training/academy_language.py src/mentra/interfaces/academy.py src/mentra/interfaces/language.py tests/unit/test_academy_language.py tests/unit/test_academy_native_corpus.py tests/integration/verify_academy_data.py
```

Use verified copies from the ORIGINAL accepted backup: tokenizer.json,
ledger/accepted.json, sentences/step-00000020.pt. Never restore either experimental
binary as accepted. The following uses a new local ledger/output for reproduction;
replace COPIED_BACKUP with its extraction directory (the original remains unchanged).
The raw command receipt records the exact historical absolute paths/environment.

```bash
.venv/bin/python -m mentra v2 restore-ledger --record COPIED_BACKUP/ledger/accepted.json --checkpoint COPIED_BACKUP/sentences/step-00000020.pt --ledger output/reproduction-ledger
.venv/bin/python tests/integration/verify_academy_data.py --corpus data/curricula/english/academy_native_v05/documents.jsonl --prior-corpus datasets/language/authored.jsonl --tokenizer COPIED_BACKUP/tokenizer.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mentra v2 academy-run --corpus data/curricula/english/academy_native_v05/documents.jsonl --prior-corpus datasets/language/authored.jsonl --tokenizer COPIED_BACKUP/tokenizer.json --plan research/academy-first-lesson/protocol/plan.json --probes research/academy-first-lesson/protocol/examination.jsonl --ledger output/reproduction-ledger --output output/reproduction-articles-001
```

Use a full Git clone containing the source commits for provenance verification.
Execution requires existing accepted checkpoint binaries, which merging code does
not restore. Future runs on different Torch/hardware may differ numerically and
must record their own outputs rather than replace these historical observations.
