# Owner and Sol data-review checklist

- [ ] Read complete lesson content, especially SVO and non-SVO, tense, pronouns, conjunctions and paragraph lessons.
- [ ] Verify grammatical correctness, coherence, cultural relevance, and accuracy of worked answers; some are illustrative, not unique.
- [x] Owner authorized public GitHub publication on 2026-11-15. No downstream reuse license selected; do not assume permissive reuse.
- [ ] Check that examples are diverse and not exclusively subject–verb–object templates.
- [ ] Verify train/dev IDs, hashes, source separation and document-boundary training behavior.
- [ ] Do not include `dev/` in tokenizer fitting or weight updates.
- [ ] Leave an independent sealed benchmark outside the model-training repository.
- [ ] Add more original/authorized reading material before full V2 training; this is only a pilot.
- [ ] Record approved dataset version and SHA-256 manifest alongside every training checkpoint.
- [ ] Preserve the same V2 lineage across curriculum stages; no silent reset.
