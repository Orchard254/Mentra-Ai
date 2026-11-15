# E-BLANK-001 — rejected at response-readiness prerequisite

2026-11-15. **No blank-replacement competence demonstrated.** All arms scored 0/16 on unseen copying and0/96 on unseen replacement. The explanatory arm failed B0TRAIN readiness, so the fixed controller stopped all arms at 128 updates. **B1/B2 were never taught; this is not evidence that an actually taught replacement operation cannot be learned.** No grammar follow-up or retry ran. The accepted student is unchanged.

## TRAIN-only diagnosis and B0 outcome

The exact accepted parent emitted empty text/EOS [2] on all 146 original TRAIN probes:copy 32, replacement 36, answer-mode 72, marker 3, position 3. These outputs do not isolate a blank-specific conceptual defect or grammar error. Sources/actual tokenIDs were frozen in protocolPR175 before heldout scoring or updates.

| TRAIN B0 | Exact answers | Requested-format compliance |
| --- | ---: | ---: |
| Accepted parent | 0/32 | 0/32 |
| Demonstrations | 31/32 | 32/32 |
| Mistake explanations | 5/32 | 10/32 |

Demonstrations learned 31 of 32 TRAIN responses, a scoped positive result from real neural updates. This is not unseen copying. Explanations achieved 5/32 correct, 10/32 format-compliant; 21 were unterminated. Both teaching arms had to pass 90% TRAIN exact+format before progression, fixed before results. Thus no B1/B2gradient updates occurred.140 examples were in the planned bank, only 32 B0 sources were actually taught. Six marker/position probes were observation-only.

## Fixed heldout evaluation

| Actual generated-answer measure | Parent | Demonstrations | Explanations | Legacy control† |
| --- | ---: | ---: | ---: | ---: |
| Unseen copy exact | 0/16 | 0/16 | 0/16 | 0/16 |
| Unseen replacement exact | 0/96 | 0/96 | 0/96 | 0/96 |
| Unseen replacement format | 0/96 | 22/96 | 0/96 | 0/96 |

The 96 core items cross 3 positions, 2 answer modes, one/two-word replacements, 2 new instruction families and 4 new sentence frames. Each 8-item position/mode/width cell scored 0/8 in every arm. New full prompts/answers, task source/template families, frames, replacement text were disjoint from TRAIN. The operation and___marker are necessarily shared. This is new task-bank material, not a guarantee all lexical pieces were absent from prior student exposure.

| Position / answer mode / replacement width | Parent | Demonstrations | Explanations | Legacy control† |
| --- | ---: | ---: | ---: | ---: |
| beginning / complete / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| beginning / complete / 2 | 0/8 | 0/8 | 0/8 | 0/8 |
| beginning / missing / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| beginning / missing / 2 | 0/8 | 0/8 | 0/8 | 0/8 |
| end / complete / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| end / complete / 2 | 0/8 | 0/8 | 0/8 | 0/8 |
| end / missing / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| end / missing / 2 | 0/8 | 0/8 | 0/8 | 0/8 |
| middle / complete / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| middle / complete / 2 | 0/8 | 0/8 | 0/8 | 0/8 |
| middle / missing / 1 | 0/8 | 0/8 | 0/8 | 0/8 |
| middle / missing / 2 | 0/8 | 0/8 | 0/8 | 0/8 |

### Fixed-index actual responses

Below are unedited demonstration-arm continuations as JSON strings, preserving the leading space. Full prompts, references, raw outputs, token IDs and EOS for ALL arms—including long failed generations—are in raw/report.json and fixed-index-unedited-examples.json. No response was repaired or replaced by the teacher verifier.

| Supplied edit and requested mode | Expected | Actual demonstration continuation | Actual tokenIDs |
| --- | --- | --- | --- |
| ___ arrived early. / insert Zelkin / missing | Zelkin | `" dog"` | `[36, 406, 107, 2]` |
| ___ arrived early. / insert Zelkin / complete | Zelkin arrived early. | `" kite"` | `[36, 111, 299, 105, 2]` |
| She spotted ___ yesterday. / insert Nimra / missing | Nimra | `" a clean sock"` | `[36, 276, 452, 397, 401, 1160, 2]` |
| We selected ___. / insert yarn / missing | yarn | `" sand"` | `[36, 119, 698, 2]` |
| We selected ___. / insert yarn / complete | We selected yarn. | `" sand"` | `[36, 119, 698, 2]` |

The explanatory arm often produced long repeated fragments; the legacy control emitted old language fragments. Frozen BPE tokens can encode long text spans: decoded paragraph length is not proof of newly composed language. The 64-token limit remained fixed; longest authored gold needed 17 tokens. Unseen failures were not used for corrections or threshold changes.

## Control-selection flaw and corrective source guard

**†The legacy control was not cleanly unrelated.** S1-02 contains “Complete with a verb: The farmer ___ maize.” S1-03 contains “Add a describing word: We saw a ___ flower.” They do not teach the supplied-text operation, but they expose blanks. Selecting them was a control-design mistake and weakens causal interpretation. The result cannot establish that explanations generally help or harm learning. All task scores/readiness/retention already fail independently of control margin.

No control was replaced, no examination was retuned, and no second canonical run occurred. Code PR #174 was subsequently updated to 789c56587f474444c838f30e45d853c9637b9d0b: new executions reject explicit___or blank-teaching text in unrelated-control sources before scoring/updates. This lexical guard is not a semantic independence certificate. The immutable historical protocol remains unchanged; current corrected code deliberately rejects its control choice. Reproduce historical observations only at the pinned historical source 26edc52, not moving main.

## Post-hoc TRAIN-only context diagnostic

After rejection, a read-only diagnostic on the same 32 TRAIN B0 examples supplied the exact answer-containing feedback context used in training. Explanatory checkpoint: 21/32 exact, 30/32 format versus 5/32 exact, 10/32 format without feedback context. It performed no updates and affected no acceptance decision. These contexts contain the gold answer; this is not unseen learning. It suggests context dependence but does not isolate cause: wording,teacher length/gold repetition,answer-label change and novel replacements remain confounded. Raw measurements and exact diagnostic script are preserved separately and explicitly labeled post-hoc.

## Retention and rejection

| Old public DEV loss (nats) | Parent | Demonstrations | Explanations | Legacy control† |
| --- | ---: | ---: | ---: | ---: |
| letters | 8.003705 | 9.029655 | 8.847425 | 9.327822 |
| sentences | 8.067797 | 9.287820 | 9.251660 | 9.732720 |

Every arm exceeded the 0.25-nat old-stage tolerance. Public sentence-stage development loss also worsened: 8.142451 → 8.885284 demonstrations, 8.807740 explanations, 8.628285 legacy control. Old behavioral next-token accuracy was 0/12 before and 0/12 after in every arm; this weak baseline cannot establish retained grammatical competence. Raw old-token predictions/continuations are preserved.

The explanatory candidate was rejected for incomplete 384-step budget, failed TRAIN readiness, all unseen exact/format categories, no gain/control margin, failed new DEV improvement and old-stage retention. All 55 task/native reasons are in raw/report.json. No best-arm selection, no new canonical student, no architecture/tokenizer replacement. The accepted ledger digest/file/weights and original backup remain unchanged; preservation-audit.json verifies them.

## Exact lineage, compute and preservation

Accepted parent fileSHA `deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`; weightsSHA `91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835`. Frozen tokenizer logicalSHA `317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8`. Recorded origin root file SHA: `a6e18fa83023424d9c95d0337761f2a20d4ada4224881bd89dc8aeaab7df85ea` → accepted sentences file above → three experimental children. All arms inherit those exact accepted parent weights. Parent 40 steps/5,120 labels → candidate 168 global steps/9,216 cumulative labels; 128 new updates each.

| Candidate | Checkpoint file SHA256 | Weights SHA256 |
| --- | --- | --- |
| Demonstrations | `c6f83ee95a1c86309e3d77bff75d36a8d4e08d4e024811e7fc53697466e0d348` | `fea4fc766eff450a737b2de1d9f32ce4ae6b22a36301b3588801b637f066530b` |
| Mistake explanations | `8cb834cbefc945a4d665ba3918448c1ac61924fe3d74f1866ff7d9ff6764e482` | `fe8495604f2273cea11f0249ad430c6f75eb93ae27abdbd02f97ec0c666ee286` |
| Legacy control† | `08c4d818ec45069ddc6bb946758c47a36fc66eb02aaead6f80dbf31fc4194434` | `e3028a0ea78adb06727f8db2543bc93a5020a6688105d18d5b89d98ae2b28868` |

Each arm: 4,096 supervised label presentations = 3,482 new + 614 old (floor 15%). Total research arms: 384 updates / 12,288 labels. Add 9 disposable target hardware-probe updates / 2,304 labels, explicitly NOT canonical students. Shared accepted history adds 5,120 labels. Unit-test/authoring costs were not metered; no overall learning-efficiency claim or paid job initiated. Training uses 12,194,688 unchanged FP32 parameters on CPU, no GPU memory allocation.

| Arm | Recorded training-loop seconds | Input-context tokens |
| --- | ---: | ---: |
| Demonstrations | 101.949 | 24,946 |
| Mistake explanations | 149.574 | 65,872 |
| Legacy control† | 60.394 | 24,995 |

Full primary command: exit 0, 712.411s including setup/evaluation. Hardware/probe details and actual placement are in each raw run.json. Explanatory input work was much larger despite equal labels/steps; this is not a compute-matched efficacy study. CPU peakRSS/authoring time were not measured. GPU execution remains unverified; Colab sign-in required. No hosted CI ran.

[Mentra_E_BLANK_001_2026-11-15.zip](https://chatgpt.com/library?file_id=libfile_e27dc6619f7081918e4ebb5c153abfdb&account_id=personal) preserves all 3 final rejected 128-step binaries, raw outputs/retention and protocol. Size 405,118,597 bytes; SHA256 `e74d55fc5c55eddd01e3c7928de55e90cf53c3ce7a88bbccff2a1090f71c7895`. Intermediate 32/64/96 recovery files remain local; their hashes are recorded, their binaries are not included in this final-candidate archive. The original accepted development backup is separate and unchanged; merging code does not restore trained weights.

## Verification and reproduction

Primary canonical run source: `26edc52e7f691ce6bf363dd7d8ec11dd1607fee5`, tree `16914158f924951afde6e1fc6c0e48184d9f2a1c`, protocol PR #175 / implementation PR #174. Fresh checkout: 246 passed, 1 actual CUDA test skipped; doctor/build/focused Ruff passed. Logs and exact command receipt are here. Post-run control guard: 245 tests passed in its source worktree,1 CUDA skip; separate logs in PR174. The corrected source plus historical protocol were assembled locally: **247 tests passed, 1 CUDA test skipped; doctor, build and focused lint passed**. Exact parents/tree are in integration-verification.json. No own PRs were merged; the integration assembly is local verification only.

```bash
git checkout --detach 26edc52e7f691ce6bf363dd7d8ec11dd1607fee5
python -m pip install -e '.[dev]'
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m mentra doctor
python -m build --no-isolation
python -m ruff check src/mentra/data/blanks.py src/mentra/data/supervision.py src/mentra/evaluation/blanks.py src/mentra/training/blanks.py src/mentra/interfaces/blanks.py tests/unit/test_blank_supervision.py tests/unit/test_blank_protocol_data.py
```

Use a verified COPY of the original backup, never the rejected archive as accepted. Restore a NEW ledger and use a NEW output folder. The protocolPR175contains the complete blank-run command; blank-experiment-command.json records actual historical absolute paths/environment/exit. This is forensic reproduction of an exposed, flawed-control diagnostic, not a fresh confirmation or permission for adaptive retries. Current corrected code intentionally refuses that control selection.

## Remaining scientific limits and next boundary

The primary blank-semantics question remains unresolved because the explanatory response-readiness gate prevented B1/B2teaching. Direct demonstrations fit known TRAIN responses but generalized 0/16 on changed copying instructions/new words, so even B0 transfer is not established. Context dependence and missing hint fading deserve TRAIN-only investigation under a separately reviewed protocol; the posthoccontextcheck cannot certify a fix. Split lexical/instruction/termination factors before another protected assessment. Do not change the architecture, refit tokenizer, reuse this examination for correction, or proceed to B3/a-an/grammar. DatasetPRs #173/#168/#169 remain separate unapproved candidates and were not ingested. Preserve the scoped positive 31/32 TRAIN result and every negative finding.
