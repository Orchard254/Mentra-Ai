# E-BLANK-001 — prerequisite before grammar

2026-11-15, owner priority / issue172. This protocol is published before any
canonical blank weight updates or heldout scoring. TRAIN-only parent diagnosis
was permitted first, as specified by the owner. E-FEEDBACK-001 remains unrun.

## Prior diagnosis and student

Exact accepted `V2/sentences-001`, checkpoint file
`deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`,
weights `91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835`;
frozen tokenizer logical SHA
`317a8cc7ad74f1d56e5ff6a6458e31f920da871eeed65f183f5720347bf622d8`.
Backup remains the original Mentra_V2_Development_Checkpoints_2026-11-15.zip,
SHA510234340bbebebff3ef38b2037e6433b93d2f6022eb275e6384bee2d99788df.

TRAIN diagnosis: B0copy0/32, B1replacement0/36, B2answer-mode0/72,
marker recognition0/3 and position naming0/3. All146raw outputs were empty,
tokenIDs[2]/EOS. Therefore the parent has not demonstrated response readiness;
these observations do NOT isolate lack of blank recognition or grammatical
misunderstanding. Full raw sources/outputs/weights/digests are recorded in
train-parent-observations.json; no rejected ARTICLES-001 weights were used.

## Teaching bank and separation

140original authorized TRAIN examples:32B0 copies,36B1 supplied replacements,
72B2 missing-text-only/full-sentence contrasts. Six D0/D1TRAIN observation-only
marker/position probes are explicitly ineligible for neural training. B1/B2 cover
beginning/middle/end and one/multiple supplied words with varied text/order.
Teacher reconstruction verifies exact supplied-text substitution, not grammar.
Feedback documents contain explanations of the actual parent's observed errors;
question/error/explanation labels are masked, and only correct answer+EOS targets
receive supervised loss. Explanations are frozen before updates, not selected
using examination mistakes. Example teacher text explicitly states what ___ means.

The112fresh public heldout questions contain16copy-readiness items and96core
replacement/answer-mode tasks. Core:3positions×2replacement widths×2answer modes
×2new instruction families×4new sentence frames. Each position/mode/width cell
has8examples. Copy prompts, core frames, instruction templates, task source
families, full answers and replacement text are disjoint from TRAIN. New words
mean new task-bank replacements, not a claim each word is absent from all prior
language exposure. Shared ___ and the operation itself are intrinsic. Neither
previous ARTICLES-001 examination nor PR168/169 unapproved examples are ingested.
No examination question or error may be used for corrective teaching or a retry.
This is public precommitment, not independently sealed confirmation.

Source bank and teacher explanations received Sol's literal-operation/source
review under the owner's instruction. This is not educator/school-grade certification.
Full mechanical hashes/row checks are in plan.json/data-audit.json; protocol unit
checks verify source/answer/family separation. Frozen-tokenizer preflight: maximum
context75tokens demonstrations,174feedback; configured256, unchanged target
context1024. Longest authored answer17tokens including leading-space/EOS;
64-token generation budget is fixed before scoring. No refit or output repair.

## Arms and bounded progression

Untouched accepted parent plus demonstrations, demonstrations+verified-mistake
explanations, equal-budget unrelated native lessons S1-02/S1-03. All trained arms
inherit the same accepted parent. No new student, no scratch canonical model.
Architecture/AdamW/seed42 unchanged. The supervised objective is explicit under
ADR0011; unrelated control retains native next-token training. Equal supervised
label presentations/steps are not equal input-context work; count both.

Schedule128steps per level,32non-PAD labels/step, total384planned steps/12,288labels
per arm if all prerequisites pass. Each step uses floor15%old-source labels by
cumulative accounting. At each level boundary, both teaching arms must achieve
≥90%TRAIN exact AND requested-format compliance. If either fails, ALL3arms stop
at that same boundary. No B1/B2 teaching before the preceding TRAIN gate passes.
Stage transitions use exact same-run optimizer/RNG/LR recovery, not weight or
optimizer resets. One fixed384-step learning-rate schedule; no schedule retuning
if an early gate fails. Save every32steps; per-stage runtime limit900seconds.

No canonical initialization or paid compute. CPU hardware preflight required;
ColabGPU may be used only with actual verified execution. Record real device,
wall time, parameter count, input tokens, supervised labels, replay and memory.
Free GPU availability is not guaranteed; current environment is CPU-only.

## Evaluation and acceptance

Measure parent before updates, every candidate after its final allowed stage,
and unrelated control on the same112questions. Record every unedited response,
tokenID, EOS flag and diagnosed error category. Exact comparison trims only outer
whitespace; case/punctuation/word order remain exact. Format compliance requires
nonempty terminated output, requested word count and no copied answer/question
heading. That is narrower than syntax/meaning. No forced-choice ranking substitutes
for actual generation.

Pass requires ≥80%exact and≥80%format on core replacement overall, every mode,
position, replacement-width and held instruction family, and each8-item core
intersection (at least7/8 for an80%threshold). Require≥25percentage-point gain over
parent and≥15-point margin over unrelated control, complete B0/B1/B2 TRAIN gates,
real weights change, unchanged ancestry/tokenizer and correct replay/budget.
All categories and failures must be shown; no pooled-score hiding.

Existing native policy ALSO requires strict improvement of TRAIN and public stage
DEV losses, and no old-stage DEV loss increase>0.25nats. Old behavioral probes:
first-next-token correctness at prefixes4/8/12/16of original accepted DEV sources,
plus raw continuations. At most10percentage-point old-token-accuracy drop. These
were not certified grammatical skills; loss or token stability does not establish
broad retention. The parent and candidate are compared on identical sources.

Only the explanatory arm may be considered for acceptance (chosen now), not the
best-looking arm after inspection. An incomplete stage schedule or failed gate
rejects it through the existing ledger process and preserves the accepted parent.
Demonstration/control candidates are experimental only. No exam-driven retry.
B3selection and grammar remain forbidden until a separately accepted prerequisite
and separately preregistered next experiment. Passing would certify only the
specific supplied-text operation tested, not general understanding or all Academy
prerequisites. On failure, preserve evidence and diagnose the observed limitation.

## Publication and commands

Implementation PR174/source0bc9b4173cdf7c4484f70b848e7cad13e30aff60,
depends on PR171. This protocol PR precedes the separate results PR.
Use a verified COPY of original backup files and a fresh local acceptance ledger.

```bash
python -m mentra v2 restore-ledger --record COPIED_BACKUP/ledger/accepted.json --checkpoint COPIED_BACKUP/sentences/step-00000020.pt --ledger output/blank-accepted
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m mentra v2 --device cpu blank-run --teaching research/blank-prerequisite/protocol/teaching.jsonl --examination research/blank-prerequisite/protocol/examination.jsonl --corpus data/curricula/english/academy_native_v05/documents.jsonl --prior-corpus datasets/language/authored.jsonl --tokenizer COPIED_BACKUP/tokenizer.json --plan research/blank-prerequisite/protocol/plan.json --observations research/blank-prerequisite/protocol/train-parent-observations.json --ledger output/blank-accepted --output output/blank-001
```

The original TRAIN diagnosis can be reproduced with `blank-diagnose` and64newtokens,
but never overwrite its historical evidence. A different environment produces its
own receipts/outcomes; it must not replace this preregistered run's evidence.
