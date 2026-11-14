# E112 bounded research task — missing letter/letters, frozen previous skills

**Question:** Can new neural weights, learned from masked-word-to-full-word supervision, restore one to three letters using the frozen E111 lineage; does previous character learning improve restoration on genuinely unfamiliar word types?

**Baseline before this experiment:** E106 known-word missing-letter *deletions* had been strong, E109 reversal failed on `exasperation`/`expensively`, and E111 identified 12 high-error POS/cloze words. Those are separate skills; do not equate their past failures with missing-letter failures.

**Training:** One new 114-way word-ID memory head, and a separate open-vocabulary character head, without changing E106/E108/E109/E110/E111 parameters. Oversample historical failure words. Candidate dataset sourced from offline cmudict. Reserve mask patterns on the known words and *whole word identities* for unfamiliar-word evaluation. Train matching random-frozen-character and wildcard-lookup controls. Use independently auditable new output files, no official checkpoint promotion. Source E105 originals unavailable.

**Recorded after developmental work:** 3 parent seeds, 700 character training steps, 500 familiar-memory steps. Parent/checkpoint hashes and old outputs unchanged, tests passed. Familiar masked recall 94.9% vs wildcard 95.3%; new-word character accuracy 8.6% vs random-source 8.2%. This is a negative result for novel-word generalization.

**Risks:** dictionary ambiguity for masked novel strings; prior masked-word exposure contaminates open-vocabulary claims if not excluded; train-time view of test performance means evaluations cannot qualify a sealed exam. Model learns word-specific identities and character statistics, not word semantics.

**Rollback:** Discard E112 candidate head files and branch; earlier model files are immutable and preserved; no merge.