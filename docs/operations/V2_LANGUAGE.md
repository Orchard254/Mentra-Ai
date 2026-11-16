# Running Mentra V2 locally

V2 is a project-owned PyTorch language student, not an API wrapper. It has its own
frozen byte-BPE tokenizer and 12,194,688-parameter causal Transformer. V1/F1 files
and research verdicts are unchanged. All commands below work as single lines in
PowerShell or a shell after installing the project from its repository checkout.

## Current measured status

The foundation path works: approved text â†’ frozen BPE â†’ native gradients â†’ atomic
checkpoint â†’ independent generation â†’ different lesson on the same weights â†’
retention checks and rollback. A bounded canonical lettersâ†’sentences development
lineage passed its declared loss-based continuation checks. A subsequent story
candidate failed new-stage heldout improvement and was rejected. The accepted
pointer remains on sentences. None of this certifies official Academy skills.

The current tiny corpus is a plumbing/development fixture. Its BPE contains very
long training-text chunks, including text from later TRAIN stages used to fit the
vocabulary. Random or weak model samples can emit those chunks without learning
their grammar. Such output is not sentence/paragraph competence. Reports include
raw token IDs, tokenizer compression diagnostics, unedited continuations and
failure cases. More varied teaching exposure and appropriate independent review
are needed; coherent paragraphs are **not demonstrated**. Do not refit the frozen
tokenizer during this lineage or silently substitute a smaller model.

## Install and measure

```
python -m pip install -e ".[dev]"
mentra doctor
mentra v2 --threads 1 probe
```

The V2 probe measures available CPU/RAM and GPU/VRAM information, then disposable
CPU target throughput. Training repeats the probe before canonical initialization.
An infeasible memory/runtime budget stops before creating canonical weights;
there is no automatic cloud purchase or architecture substitution. The synthetic
probe is not a promised end-to-end rate. All shipped validation evidence is Linux
CPU; Windows has not been executed in this environment.

## Prepare the frozen tokenizer

```
mentra v2 fit-tokenizer --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --output output/my-v2/tokenizer.json
```

The loader requires explicit rights, provenance, source version/hash, language and
stage. This self-authored fictional teaching fixture is CC0. For other corpora,
obtain the appropriate permission and do not commit private data. Partition by
source/story/template family before fitting. Only TRAIN records fit BPE; public
DEVELOPMENT is for diagnostics; sealed confirmation must be prepared separately
and kept outside this public development workflow. Corpus metadata never becomes
model text. Existing frozen tokenizer files cannot be overwritten with new bytes.

## Train once, then recover exactly

```
mentra v2 train --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --tokenizer output/my-v2/tokenizer.json --output output/my-v2/letters --steps 40 --eval-every 10 --stop-after 20 --stage letters --lesson-id V2/letters-001 --max-runtime 600
mentra v2 recover --checkpoint output/my-v2/letters/step-00000020.pt --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --tokenizer output/my-v2/tokenizer.json --output output/my-v2/letters
```

`--steps` fixes the full LR schedule before training. `--stop-after` interrupts at
a declared smaller step count without changing that schedule. Recovery inherits
all saved options, verifies engine/Torch identity, source/tokenizer/config hashes,
and restores optimizer, CPU/Python RNG and sampler state. Use the same code and
runtime for bit-identical recovery. Changing datasets is a NEW lesson, not recovery.
For bounded unit checks, `train --smoke --length 16 --steps 4` uses the disposable
926,336-parameter smoke profile; it cannot be called the canonical V2 student.

Native checkpoints are immutable per-step files; `latest.json` advances atomically.
Run directories must be distinct for distinct lessons/candidates. No weight bytes
are committed to Git. Checkpoints contain safe-loadable native state and a frozen
tokenizer snapshot, so inference does not require a training corpus or teacher.
Load only trusted artifacts; weights-only loading and strict schema checks are not
a reason to accept an unknown source's checkpoint or private-data upload.

## Continue the accepted development student

```
mentra v2 accept-root --checkpoint output/my-v2/letters/step-00000040.pt --ledger output/my-v2/ledger
mentra v2 continue --ledger output/my-v2/ledger --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --tokenizer output/my-v2/tokenizer.json --output output/my-v2/sentences --stage sentences --lesson-id V2/sentences-001 --steps 40 --max-runtime 600
```

`accept-root` is a separate, explicit DEVELOPMENT decision: initial letters/words,
completed budget, actual weight update, lower training and public heldout loss.
It grants no F1/F2/K0 or language mastery. Later lessons load only the latest
accepted V2 weights. Optimizer reset is explicit; initial child weights must hash
to the parent's final weights. Current/replay IDs and data hashes are tracked.
Within-grade lessons automatically select new training documents of that grade,
excluding already accepted source IDs. Supply prior documents too so their
hashes, replay data and retention coverage can be verified. The tokenizer remains
frozen when new text arrives. Do not skip curriculum prerequisites.

The baseline reserves floor(15% of current-lesson label presentations) for earlier
training sources. This counts non-PAD tokens, not examples. Before/after public
losses are measured for every prior stage. The predeclared development policy
requires new train/dev improvement and permits at most +0.25 nats per prior stage.
A failed candidate and decision are preserved; the accepted pointer never moves.
Policy changes require an explicit documented amendment, not a hidden threshold
change after failure. This is not a promise of perfect retention or efficiency.

If a new lesson is interrupted, `v2 recover` resumes that candidate exactly. When
its full budget finishes, review it without reinitializing or retraining:

```
mentra v2 review-candidate --checkpoint output/my-v2/sentences/step-00000040.pt --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --tokenizer output/my-v2/tokenizer.json --ledger output/my-v2/ledger
```

The current accepted parent and candidate parent hash must still agree. An old
candidate cannot overwrite a newer accepted child. Failed decisions are not
silently promoted. Legacy V1 acceptance files are never used as V2 ledgers.

## Generate and evaluate independently

```
mentra v2 generate --checkpoint output/my-v2/sentences/step-00000040.pt --prompt "The" --max-new-tokens 40
mentra v2 generate --checkpoint output/my-v2/sentences/step-00000040.pt --prompt "A small bird" --sample --seed 42 --temperature 1 --max-new-tokens 40
mentra v2 evaluate --checkpoint output/my-v2/sentences/step-00000040.pt --corpus datasets/curricula/english/academy_native_v05/documents.jsonl --stage sentences --prompt "The" --prompt "In the morning" --max-new-tokens 40 --output output/my-v2/evaluation.json
```

Generation is greedy by default, seeded sampling when requested. Output is unedited;
raw token IDs preserve evidence when malformed UTF-8 requires replacement characters.
Reports contain token-weighted heldout loss/perplexity, character/word repetition,
a punctuation-only sentence completion heuristic, earlier-stage retention and a
0â€“2 grammar/completeness/coherence/topic rubric. Human review starts as null, never
an automatic pass. Parent-based retention is explicitly unavailable if its artifact
is missing; use `evaluate --parent-checkpoint PATH` with a hash-matching copied
parent when needed. An evaluation beyond recorded teaching exposure is rejected:
advanced grammar/reasoning is not an early qualification exam.

## Restore a copied checkpoint and ledger

Keep original file SHA-256 digests with verified backups. The native generation
command can load a copied checkpoint directly. To use the same accepted student
on a different machine without rewriting the original acceptance evidence:

```
mentra v2 restore-ledger --record output/v2/ledger/accepted.json --checkpoint output/v2/sentences/step-00000020.pt --ledger output/v2/restored-ledger
```

This verifies copied bytes and native weight identity, preserves the old record,
and writes an audited relocation into a NEW ledger. It never retrains or modifies
the checkpoint. Use a runtime matching the recorded PyTorch version for artifact
fingerprint verification; exact same-run CPU recovery is also engine-scoped.

## Delivery and later work

All stages are separate stacked PRs, self-reviewed under the owner's explicit
instruction. GitHub-hosted CI is credit-blocked; actual local source SHA, commands,
exit codes and logs are in `research/v2-implementation/`. G00/branch protection is
not bypassed. No public model release, paid compute, scraping or deployment occurs.
Memory/semantics/reasoning beyond this retention baseline remain a separate phase
requiring specifications grounded in measured language behavior.
