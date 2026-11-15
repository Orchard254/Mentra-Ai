# Canonical V2 development lineage and rejection evidence

Owner-authorized self-review, not independent Academy acceptance. No V1 skills
are transferred. Fixed policy: strict train and public-development improvement,
per-prior-stage loss increase at most 0.25 nats; declared before continuation.

Exact commands (all exit 0, Linux CPU, PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1):

```
.venv/bin/python -m mentra v2 accept-root --checkpoint output/v2/root/step-00000020.pt --ledger output/v2/ledger
.venv/bin/python -m mentra v2 continue --corpus datasets/language/authored.jsonl --tokenizer output/v2/tokenizer.json --output output/v2/sentences --ledger output/v2/ledger --lesson-id V2/sentences-001 --stage sentences --steps 20 --length 128 --max-runtime 120
.venv/bin/python -m mentra v2 continue --corpus datasets/language/authored.jsonl --tokenizer output/v2/tokenizer.json --output output/v2/stories --ledger output/v2/ledger --lesson-id V2/stories-001 --stage stories --steps 20 --length 128 --max-runtime 120
```

Unedited reports include parent/child/file/weight/source digests, sample IDs/text,
metrics and counters. Two different accepted teaching corpora (letters then
sentences) update one target lineage. Each new lesson presents 2,176 current and
384 replay labels (15%). The story candidate is **REJECTED**, with the accepted
pointer kept at the sentence checkpoint. The candidate remains available for
failure diagnosis. Do not weaken thresholds or declare story/paragraph mastery.

Loss changes and saved samples are developmental observations, not language
understanding, efficiency superiority or grammatical paragraph evidence. The
small corpus and heavily fitted BPE invite overfitting. Checkpoint binaries stay
outside Git. Global count includes teaching of the rejected candidate, while the
accepted student pointer excludes those rejected updates.

The story run used the current engine fingerprint guard. Earlier root/sentence
runs preceded that guard and cannot be called exact-recoverable under changed
engine code; explicit new-lesson loading remains supported and hash verified.
Current-engine CPU exact recovery has its own bit-identical tests.
