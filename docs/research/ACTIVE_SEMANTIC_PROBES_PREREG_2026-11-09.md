# Mentra Active Functional Repair V1 — preregistration

2026-11-09. Status: **PRE-REGISTERED BEFORE FRESH SEEDS 11701–11705**. Research-only additive work on `research/concept-formation-v1-2026-11-09`. Prior public development seeds **11601–11603** were used to design this test; the five fresh seeds have not been inspected at preregistration. They are public synthetic seeds, not a sealed terminal. Do not retune after seeing them.

## Hypothesis

A learner that holds **all bijective interpretations of eight anonymous action IDs** can use current frozen knowledge to ask *fewer* targeted Boolean concept questions than a fixed schedule of 16 singleton action × concept labels, while avoiding false unique-identity claims and retaining earlier concepts. The learner receives Boolean answers for **chosen subsets of anonymous actions**, but **never** receives physical factor IDs, teacher formulas, concept training examples, evaluation labels, or the correct action permutation. It may use 48 fixed candidate probe masks: eight single-action masks, all 28 pairs, and 12 SHA-ranked triples. These masks are chosen **independently of hidden law, seed, or teacher answers**. A query identifies one of two learned frozen concepts and one observed-action mask.

## Fixed learner

`mentra/active_semantic_probes.py` represents all 8! = 40,320 bijections initially. After each trusted Boolean label it retains only consistent mappings. It chooses the action-mask/concept query that maximizes the smaller of the two possible surviving groups, tie-breaking toward fewer physical interventions. It stops selecting when every surviving mapping produces the same prediction **on the entire 256-state Boolean universe for both learned concepts**, **not** based on held-out test states. It does NOT claim unique action identity; 144 permutations may remain. A further **two deterministically selected held-aside verification labels** (one for each frozen concept) are required for the *study's* audited success gate, and are counted separately. Contradiction revokes support. The learner keeps a bounded set of transient question identities and compressed candidate-version space, not past training objects; the teacher driver separately records an experiment transcript for auditability. NumPy is used for CPU vectorization, no neural gradients.

## Experiment data and policies

- Seeds **11701–11705**, exactly, all retained and reported, no replacement or selection.
- 26 noisy raw sensor channels, five sensor frames per object, eight controlled binary interventions, three hidden sensor replicas per action factor. Source room and target room have independent sensor layouts. The new room has both an independent sensor layout and a **full arbitrary permutation of action IDs** (harder than a cyclic shift). Misleading response timing is supplied but never used by the active verifier.
- **No source/target/test/probe overlap** in the 256-state world: 48 potential probe-action states reserved (even unused ones), 80 source concept-label training states, 64 target concept-label training states, and **64 held-out new-room states**. Partition established with hidden room permutation in the **teacher-only study driver**, not passed to learner. The source concept is a learned 3-factor parity; the target concept is a learned 4-factor parity formed by XORing source with one additional factor. Student receives neither formula, nor correct source/target input components; these are engineered target families.
- Compare (a) adaptive labels selected until whole-domain consensus, plus 2 held-aside audit labels; (b) prior fixed **16** one-hot concept probes; (c) **8** random valid probe labels; (d) **16** random valid probe labels. Random order seeded by SHA-256. All arms evaluate exact same 64 held-out states and both frozen concepts; random arms do not get hindsight early stopping or cherry-picked schedules.
- Report for each arm: source/target correct, covered, full mastery, number of trusted teacher labels, total number of intervention actions activated (a multi-action query costs more physical interventions), number of compatible mappings, and whether entire domain reached functional consensus. For active also report number of training questions and separately counted audit questions, and audit status. Distinguish *coverage* from *conditional accuracy*. Compare marginal new-room labels and **cumulative** labels (80+64+new-room), and include 3×8×32=768 unlabeled grounding transition pairs per seed plus sensing.

## Prespecified judgment

**Active FEASIBILITY PASS** only if ≥4/5 seeds have (i) full source AND target held-out accuracy/coverage 64/64 each, (ii) full-256-state functional agreement, (iii) 2/2 held-aside audits correct, (iv) ≤12 new-room labels total including two audits, (v) sources remain unchanged, and (vi) fewer labels than passive16. Separate descriptive evidence on random8's full-domain agreement and actual retained predictions, regardless of whether random8 happens to score 64/64 on a particular seed. **Do not claim a statistical advantage over an eight-question random policy without a matched paired-seed comparison and adequate trials.** A failure must be preserved rather than retuned. Fixed passive16 and random16 use 16 labels with no external audit; the audit requirements are asymmetric and reported as such.

**Known limitations**: a trusted teacher is still required, the concept grammar and intervention index set are engineered, the user has already seen development results, and the hypothesis universe 8! is finite. The model is not solving language meaning, open-world causal representation or a general unsupervised question-answering task. The two held-aside audits reuse the same teacher channel and thus are not independent data-source corroboration. A malicious or systematically wrong teacher could mislead the candidate set. No Foundation V1 state or PR #25 to be changed; PR #26 remains draft.

## Byte locks before fresh evaluation (SHA-256)

- `mentra/active_semantic_probes.py`: `e634b4d2c8f20d8b6b50a73d0d69500458c75cfd012a58d19172049ab64f0ba1`
- `mentra/active_semantic_probe_study.py`: `d6e96900715cfa4e716cc4e9ffb7f8643af049b18d9252ce52090e4ba7df541a`
- `tests/test_active_semantic_probes.py`: `43c6f7fcdd2d448058d61ed03e83581b8dd5a5a11e8f4bbb8b34d52cd601c5d5`
- `scripts/run_active_semantic_probes_cpu.sh`: `6c241e7fc2b9442b9c837dfe813a73144c9b6b3fd78b5c39b69f548971a61417`

Before running fresh seeds: 9/9 new focused tests passed on Python 3.13.5 with NumPy 2.3.5; developmental 11601–11603 each finished with 8 active selection labels +2 held-aside audits and 64/64 source/target accuracy. No new fresh-seed result was used to choose thresholds or code.
