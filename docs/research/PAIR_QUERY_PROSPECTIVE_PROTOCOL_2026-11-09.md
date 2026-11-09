# Prospective proof-of-generalization probe: pair query, not sequence continuation

Date: 2026-11-09. Status: **read-only protocol feasibility; not a preregistered / owner-approved optimizer experiment**. Existing Foundation V1 outcomes, frozen thresholds, a1/a2, development/confirmation seed locks and baseline authorization remain unchanged.

## Why the existing sequence test is insufficient

The current 12-symbol two-back recurrence rules are **finite-state deterministic maps** on 144 ordered pairs. Exhaustive enumeration of **all** 144 states per operation gives:

| Skill | Operation | Maximum recurrent cycle | Maximum transient before cycle | Maximum distinct states before first repeat |
| --- | --- | ---: | ---: | ---: |
| S02 | (a+b) mod 12 | 24 | 0 | 24 |
| S04 | (a-b) mod 12 | 24 | 0 | 24 |
| S06 | (a+2b) mod 12 | 8 | 0 | 8 |
| S08 | (2a+b) mod 12 | 6 | 2 | 8 |
| S10 | (a+2b+1) mod 12 | 8 | 0 | 8 |

All current long T2 prompts are 48..63 payload tokens. The complete two-back context-to-target transition for the final output has therefore already appeared earlier in the same input. Independent enumeration of **selection-only** Foundation T2 examples finds **256/256 exact in-prompt lookup witnesses for every recurrence skill**. An in-context pair lookup could recover their outputs without calculating modular arithmetic. This is a *benchmark feasibility finding*, not an observation about Mentra's actual model.

Even if every particular pair were withheld from **training**, the existing long sequence could supply its answer *at evaluation time*. Filtering training starts or final output tokens cannot repair that issue. The original T2 remains useful for measuring long-input extrapolation, but is **not sufficient alone** for demonstrating unseen-state arithmetic generalization.

Code: `mentra/recurrence_orbit_feasibility.py`; source-only tests: `tests/test_rule_query_research_preflight.py`.

## New, separate pair-query format

Introduce a *new* benchmark, not a silent modification to Foundation's frozen S01–S05 protocol. The learner is asked to solve `~cue|ab>c|de>f|xy>` with target `z`. Here `ab>c` and `de>f` are **different** rule-consistent demonstrations, and `xy` is an ordered query pair **unseen as an input pair anywhere in the learner's current-skill training or demonstrations**. The answer to `xy` is not visible earlier in the prompt; this rules out the direct two-back dictionary and within-prompt answer copy, though other shortcuts and structural generalization remain possible.

- Vocabulary: existing `abcdefghijkl` as numbers 0..11, exactly 144 ordered pair states including same-symbol pairs. These are a **new data task**, not the Foundation original distinct-start-tuple generator.
- Split algorithm fixed by SHA-256 of `MENTRA_PAIR_QUERY_PROSPECTIVE_V1|skill_id|pair`: 108 training query pairs, 16 selection query pairs, 20 terminal sealed query keys per recurrence skill. The terminal queries are **not generated/scored** in the feasibility audit. Trainer must never be allowed to select sealed queries, and selection is available only to subsequent approved design selection—not model training.
- Demonstrations sampled by another fixed SHA-256 ordering from **training pairs only**, excluding the query pair. Use 2 or 6 demonstrations, each with 2 deterministic replicas per query. The last-target supervision is proposed; no trainer has been implemented. Input lengths are **16 or 36 tokens**, both inside the frozen model's 64-position maximum. Inputs remain task-aware via the two-byte digit cue.
- Per rule, prospectively available source-data rows: 432 train and 64 selection. These are *row types*, not an authorized example-exposure budget. Future training example/optimizer-step accounting must include repeated presentations and screening/evaluation.
- Leakage invariant: no selection pair may occur as a **training query pair or any demonstration input pair**, and no evaluation query pair may appear among its own demonstrations. A cue-specific two-token training dictionary **abstains on all selection queries by construction**.
- Analytic rule generator solves all rows by construction. That does not certify learnability, transfer, student performance, or real language understanding.
- Pairs are held out *within a skill*; the alphabet is not novel. A new within-skill unseen-symbol probe is still an independent unsolved requirement.

Pure-data generator/preflight: `mentra/pair_query_probe_preflight.py`.

## Independent static control observations (not neural results)

For all 5 recurrence skills, an independently written mathematical reproduction confirmed 108/16/20 pair partitions, 16/36 prompt lengths, no demonstration/test-pair overlap, and 64 valid selection prompts per skill. Two intentionally trivial controls, scored on the selection examples only:

| Skill | Cue-majority output on selection | Copy last demonstration target |
| --- | ---: | ---: |
| S02 | 0/64 | 3/64 |
| S04 | 4/64 | 3/64 |
| S06 | 0/64 | 4/64 |
| S08 | 0/64 | 4/64 |
| S10 | 0/64 | 7/64 |

These do **not** establish a complete anti-shortcut baseline suite. A learned approximation to arithmetic, an alternative state machine, or more sophisticated composition of example pairs may still succeed.

**Potential uncued follow-up, still UNIMPLEMENTED:** If the digit cue is withheld, demonstrations should identify a rule among the *five preregistered candidate recurrence operations*. Independent enumeration found the following numbers of **selection demonstration sets uniquely identifying the source rule**:

| Skill | 2 demos (out of 32) | 6 demos (out of 32) |
| --- | ---: | ---: |
| S02 | 30 | 32 |
| S04 | 26 | 32 |
| S06 | 29 | 32 |
| S08 | 31 | 32 |
| S10 | 32 | 32 |

Thus a *six-demo* neutral-cue candidate is structurally feasible against the **closed five-operation hypothesis class**. But it would need **independently designed neutral-cue training**: simply replacing a learned digit with `?` in validation is a distribution shift. Identifiability against five functions does not mean identification of arbitrary new laws.

## Failure conditions and decision discipline

- If a holdout pair appears in current-skill training or demonstration inputs, fail the split before any training.
- If a queried output already appears within its demonstration context for the **same exact ordered pair**, fail direct-in-context generalization certification.
- If all output targets are predictable by a predeclared trivial control, redesign *before* seeing neural results. Do not relax requirements after outcomes.
- If a student fails heldout pairs but scores well on the old long T2, report **long-sequence success / rule-state generalization not demonstrated**, not a universal understanding claim.
- If the student passes heldout pairs but not paired scratch/old-skill retention, report **local heldout-pair generalization only**. No lifelong-learning breakthrough.
- If skill cue remains essential, label **TASK_AWARE / CUE_SUPPORTED**. Independently test neutral-cue tasks only with unique-example rule identification verified before training.
- If a learned frozen base beats scratch but not a matched frozen random or unrelated base, there is **no source-specific learned representation reuse evidence**.
- Count all adapter storage, base pretraining examples and steps, sample-screening overhead, cumulative cost and right-censoring. Do not hide prior costs or permit old-skill data to enter optimizer batches.

## Current execution boundary

The source and unit tests are committed on a draft research PR; the exact-checkout read-only GitHub Actions job attempted on run `42563269978` and **failed before any steps**, so the repository tests **have not run** there. Its single job had `steps=[]`. The root cause is unknown; it is not evidence of Python failure. A separate static mathematical reproduction was executed independently, but no PyTorch model, optimizer or Foundation baseline was run.

The next valid experiment requires separately approved, explicit pre-registration of train/validation data construction, read-only leak checks at actual batch boundaries, the comparator arms, independent seeds, selection/sealed discipline, and signed operator authorization. This research proposal **does not bypass the existing Foundation V1 `BASELINE_BLOCKED_A1_UNDERSTANDING_PROBES_UNIMPLEMENTED` stop gate**.

Relevant scientific context:
- Hupkes et al., *A taxonomy and review of generalization research in NLP*, Nature Machine Intelligence, 2023, https://www.nature.com/articles/s42256-023-00729-y
- Lee, Jung, Moon, *Continual Learning in the Presence of Spurious Correlations*, ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/hash/a46adbe2f0ca0e16ef8857e188991ad7-Abstract-Conference.html
- Julian, Koh, Bifet, *Building adaptive knowledge bases for evolving continual learning models*, 2025, https://www.nature.com/articles/s44387-025-00028-4

**Empirical learner result: NONE.** This is a deterministic benchmark construction proposal with independently validated structural arithmetic, not an evaluated model.
