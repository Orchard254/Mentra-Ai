# Mentra V2 training on Google Colab

This runbook continues the accepted V2 student. It does not create a new model,
refit the tokenizer, or replace the accepted checkpoint until the normal lineage
and development checks pass.

## 1. Start Colab and select a GPU

Use a GPU runtime, then verify it:

```python
import torch
assert torch.cuda.is_available(), 'Select Runtime > Change runtime type > GPU'
print(torch.cuda.get_device_name(0))
```

Clone the implementation branch and install the project:

```bash
!git clone --branch experiment/answer-masked-replay-colab https://github.com/Orchard254/Mentra-Ai.git
%cd Mentra-Ai
!pip install -e '.[dev]'
!python -m compileall -q src tests
!pytest -q tests/unit/test_documents.py tests/unit/test_language_training.py tests/unit/test_continuation.py
```

## 2. Upload the inputs

Upload these files to /content:

- The exact accepted accepted.json from output/academy/ledger/.
- The exact checkpoint file referenced by that record.
- The previous accepted lesson corpus (unchanged, including its TRAIN and DEVELOPMENT documents).
- The new lesson corpus as V2 JSONL documents.

The checkpoint must match checkpoint_sha256 in accepted.json. It contains the
frozen tokenizer; extract it rather than fitting a new tokenizer:

```python
from mentra.artifacts.language import load, tokenizer_from_state

parent = load('/content/accepted-parent.pt')
tokenizer = tokenizer_from_state(parent)
tokenizer.save('/content/tokenizer.json')
print('parent weights:', parent['weights_sha256'])
print('tokenizer:', parent['tokenizer_sha256'])
```

Merge the old accepted corpus records and new lesson records into one JSONL file.
Do not modify the old accepted records; the continuation code checks their exact
IDs and source hashes for lineage, replay and retention.

Relocate the ledger after verifying the uploaded checkpoint bytes:

```bash
!mentra v2 restore-ledger \
  --record /content/accepted.json \
  --checkpoint /content/accepted-parent.pt \
  --ledger /content/ledger
```

## 3. Corpus contract

Every V2 JSONL record needs a unique ID, text, approved rights/license and
provenance receipt, SHA-256 of the exact UTF-8 text, language, stage, source
family, template family, version, storage location and split. TRAIN and
DEVELOPMENT are separate; no family or template family may cross splits.
Sealed exam data must not be in the teaching corpus.

The accepted checkpoint records only the letters stage. The next permitted
lesson stage is sentences. The new corpus must actually contain sentence-level
teaching material; do not relabel arbitrary unrelated raw data as sentences.
All new TRAIN text must round-trip exactly through the accepted frozen tokenizer.

## 4. Run the first continued lesson

For ordinary text/pretraining examples, use the standard causal language-model
objective:

```bash
!mentra v2 continue \
  --corpus /content/mentra-v2-corpus.jsonl \
  --tokenizer /content/tokenizer.json \
  --ledger /content/ledger \
  --output /content/mentra-runs/sentences-pretrain-001 \
  --lesson-id V2/sentences-pretrain-001 \
  --stage sentences \
  --steps 500 --length 256 --batch-size 8 --eval-every 25 \
  --replay-percent 15 --device cuda --max-runtime 3600
```

Replay and current lesson are now budgeted in actual supervised target tokens.
The declared 500-step budget presents up to 1,024,000 target tokens (about
870,400 current-lesson tokens and 153,600 replay tokens at 15%); repeated draws
are counted as presentations, not unique corpus tokens. Development early
stopping may end the run earlier.
Replay keeps the previous causal-text objective; current examples can use either
full-text prediction or answer-only supervision.

For a corpus specifically authored as verified worked-answer dialogues, add
--answer-masked. This masks teacher/prompt text and supervises only each complete
student response, including its intermediate working and final answer. Do not
use answer masking on ordinary unstructured pretraining text.

## 5. Inspect the result

The command writes immutable step checkpoints, run.json, a continuation report
and a decision record under the run/ledger folders. A development acceptance is
not independent mastery or general reasoning. Preserve the original parent
checkpoint and both old and new corpus receipts.

## Colab device notes

- --device cuda fails early rather than silently falling back to CPU.
- --device cpu is the default; --device auto selects CUDA when available.
- Training and evaluation run on the selected device.
- Checkpoints are serialized with device-independent verified weight hashes.
- Training uses float32; mixed precision is deliberately not added without
  numerical-path and recovery tests.
- If the new material is a worked arithmetic/reasoning set, store each example's
  full prompt and worked trace in the text, end it with a line such as
  "Worked answer: Start at 3. Count forward one, two steps. The answer is 5.",
  and set that record's optional answer_prefix field to "Worked answer: " (including
the final space so the generated response begins with a word boundary).
  Then use --answer-masked so only the complete trace/result is supervised.
  Keep this distinct from generic language pretraining.
