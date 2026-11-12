# Active agent queue — current highest priority

## Status

**Rebuild foundation: implementation ready for review and integration.** Do not label the student as qualified for general-purpose language use.

## Task MENTRA-001 — Verified checkpoint/restore + held-out training pipeline

- **Done when:** a fresh checkout installs, executes in-memory native gradients, trains on explicit disjoint text files, saves `best.pt`/`latest.pt`, resumes to identical CPU weights from the same seed and protocol, refuses stale data or unsupported schema, runs independent inference, and passes offline tests.
- **Owners:** AI coding agents. **Owner action:** none.
- **Files:** `src/mentra/{model,tokenizer,datasets,train,checkpoints,inference,cli,doctor}.py`, `tests/test_foundation.py`.
- **Validation:** `mentra doctor`, `pytest -q`, `mentra train ...`, `mentra generate ...`. Keep outputs in ignored `output/`.
- **Acceptance threshold:** no invented model capability or fake historical checkpoint restoration.

## Next task MENTRA-002 — Real language data and independent capability baseline

- **Deliverable:** small legally usable and heterogeneous train/diagnostic/validation/holdout datasets, documented provenance + license, deduplication/contamination tests, and a measurable native text-model baseline beyond copied templates.
- **Success:** independent response quality/perplexity and meaningful instruction/reading test report compared against equal-compute scratch controls; full GPU/CPU/data costs and failures included.
- **Constraint:** no paid compute, no open-weight pretrained initialization, no sealed research seeds and no model release without demonstrated utility.
- **Only if independently necessary:** ask owner to authorize a Colab/cloud session or provide a licensed external teacher API.

## Next task MENTRA-003 — Adaptive concept learning versus matched fixed lessons

- **Deliverable:** validated arithmetic/concept generator, preregistered split/diagnostic protocol, adaptive teaching loop, identical-resource fixed/random controls, error-category report and independent heldout evaluation.
- **Success:** repeated improvements after all teacher/student cost is charged, or explicit negative result followed by focused diagnosis.
- **Do not:** treat an expert teacher's natural-language explanation as verified mathematical ground truth, or leak final evaluation examples into lesson selection.
