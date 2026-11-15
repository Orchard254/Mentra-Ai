# Fresh Academy development pilot

Owner authorization, 2026-11-16: start afresh, demonstrate experimental learning
locally before considering Google Colab for the remaining grades. This explicitly
authorizes a new experimental lineage, not deletion or replacement of old evidence.

## Question and fixed design

Can the existing V2 Transformer learn the Academy's input-dependent mapping lesson?
Use the fixed 6-layer, width-384, 12,194,688-parameter architecture. No architecture
change, pretrained teacher, inference lookup or symbolic answer replacement.

The old frozen tokenizer is unavailable locally. This **separate** lineage fits
and freezes its own 4,096-token BPE on approved TRAIN documents from
`data/curricula/english/academy_native_v05/documents.jsonl`.
It does not claim continuity with, or compatibility with, the old accepted tokenizer.

Use the 30 original F1-01 TRAIN exercises from the Academy attempt-first pack,
with deterministic verification of each supplied mapping answer. Exercise release
flags remain unchanged: draft material is used under the current owner's explicit
experimental request, not declared ready for official Academy promotion.
F1-01 is a data lesson identifier here, not reopening V1 qualification.

Use native answer/EOS-only cross entropy with prompt labels masked, fresh AdamW,
seed 42, peak learning rate 0.0003, 2% warmup and cosine decay, batch 8 and 300
updates. This is **unaided corrected practice**, not an attempt-first versus
teach-first comparison. First lesson: no prior skill/replay inventory.
Subsequent lessons must continue its safe weights with at least 15% rehearsal
and a separately declared retention criterion.

## Measurements set before scoring

The script writes its contract before tokenizer fitting, model initialization or
baseline scoring. Run output is under ignored `runs/fresh-academy-v2/`.

- Initial and final exact terminated TRAIN accuracy.
- Initial and final accuracy on 32 public diagnostic questions derived from the
  eight existing public F1-01 diagnostic mappings.
- For each mapping, ask both keys, then swap their values and ask both again.
  Report accuracy of fully correct query pairs, not just aggregate item accuracy.
- Development targets: TRAIN >=95%, diagnostic >=90%, fully correct pairs >=90%.
  All must pass. These are experimental criteria, not school-grade graduation.
- Raw neural generations, token IDs, supervised/input tokens, native weight hashes,
  checkpoint hashes, optimizer steps, loss curve and elapsed training time.

Public diagnostics never enter gradients. They share the Academy task template
and familiar answer vocabulary: a pass would establish only bounded mapping
transfer, not broad language understanding, unseen-vocabulary copying, lifelong
retention, or completion of a grade. One run cannot establish a method comparison.

## Interpreting failures

- Poor TRAIN performance: investigate optimization, supervision alignment,
  response/termination readiness and exposure budget before claiming rule failure.
- Good TRAIN, poor public diagnostics: investigate shortcuts, training variation
  and task transfer; memorization is not evidence of architectural impossibility.
- Good diagnostic transfer: proceed to a separate lesson and measure retention.
  Do not move directly to all remaining grades.

Any architecture intervention must have a specific hypothesis and a controlled
comparison. A generic failure does not demonstrate a missing neural mechanism.

## Reproduction

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python scripts/train_academy_pilot.py --out runs/fresh-academy-v2 --steps 300 --batch-size 8 --max-seconds 600
python -m pytest tests/unit/test_fresh_academy_pilot.py -q
```

Use a new output directory for a separately authorized run. The script never
overwrites an existing run or any accepted checkpoint. No hosted CI or GPU
execution is claimed.

## Local engineering verification

Executed on Windows, Python 3.14.7, Torch 2.15.0+cpu:

- `python -m pytest -q`: **337 passed, 3 skipped**, 193.21 seconds.
  All three skips require actual CUDA hardware, which is unavailable.
- `python -m ruff check scripts/train_academy_pilot.py tests/unit/test_fresh_academy_pilot.py`:
  passed.
- `git diff --check`: passed for tracked changes; new files also checked at staging.

These are engineering results, not evidence that the student learned the lesson.
