# Unedited model-only development samples

Command (Linux CPU, exit 0):

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mentra v2 evaluate --checkpoint output/v2/sentences/step-00000020.pt --corpus datasets/language/authored.jsonl --stage sentences --prompt "The" --prompt "A small bird" --prompt "In the morning" --max-new-tokens 40 --sample --output research/v2-implementation/evaluation/canonical/sentence-samples.json
```

The JSON is an unedited native checkpoint report with all token IDs, samples,
heldout/source hashes, per-stage retention and null (not completed) human rubric.
Surface punctuation is not a grammar verdict. No teacher or grammar repair runs.

**Failure finding:** the tiny BPE fitting corpus creates very long merge tokens.
The model emits fragmented, repetitive splices of those stored training passages,
including passages from later TRAIN stages that fitted the tokenizer but have not
been neurally taught. Such passages are dictionary compression, not evidence of
later-stage knowledge, original composition or grammar comprehension. Sampling
forty IDs can produce thousands of characters for that reason. The frozen lineage
is preserved; no tokenizer refit or architecture substitution is made to hide it.
The report exposes max token bytes and count of tokens longer than 64 bytes.

The canonical story lesson failed its new-stage development gate and remains
rejected. Paragraph/advanced evaluation of the accepted sentence checkpoint is
blocked by exposure checks. Further useful language competence requires more
varied legitimate teaching and measured evidence, not stronger claims from this
small fixture. F-stage implementation is operational; sentence/paragraph mastery
is **not** demonstrated.
