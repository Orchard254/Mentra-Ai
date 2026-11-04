# Mentra V0.8 — Controlled compositional recombination

**Status: completed research experiment; no official model promotion.** Official stable checkpoint remains V0.3. Both V0.8 checkpoints are experimental and continue from the exact SHA-verified V0.7 weights.

## Question

Can broader exposure to **combinations of familiar language components** improve extraction of novel actor/action strings from *complete sentence structures* that were withheld during training, compared with sampling a small set of fixed templates?

This tests a narrow kind of *combinatorial generalization*. It does not measure open-ended English understanding.

## Predefined components and splits

- Four optional prefixes: none, `Now`, `Today`, `At dawn`.
- Four role frames: `{actor} did {action}`, `{action} by {actor}`, `Agent {actor} task {action}`, `{actor} chose {action}`.
- Three endings: `.`, ` here.`, ` today.`.
- **48 total complete combinations**. Per seed, **26 training**, **11 validation**, **11 final test** combinations. **Every individual component appears in training** but withheld complete combinations are absent from current training. The old V0.7 exact sentence structures fitting this grammar were explicitly reserved for V0.8 **training**, never for V0.8 validation/final testing.
- Fresh 3–4 character actor/action words from the nine-character alphabet `abcdefghi`, excluding all V0.5, V0.6, and V0.7 generated words. Separate 300-word pools per role for training and 32 per role for each validation/test split.
- 240 training actor/action pairs, giving 6,240 examples per skill across 26 combinations; 32 lexical pairs × 11 combinations × two skills = **704 held-out questions per seed**. These 704 questions are **correlated**, because the same 32 word pairs are reused across 11 combinations and two questions.
- The final test was accessed **only after selecting checkpoint weights** using validation and earlier-skill regression gates.

## Fair comparison

Two arms started from the identical V0.7 checkpoint for each seed, with independent optimizer initialization and **600 optimization steps**, batch size 16, AdamW learning rate 0.00035, CPU only, and identical retention/rehearsal schedules.

- **Restricted control:** sample the same training words from **four fixed full sentence combinations**, selected to cover the component categories.
- **Component-diverse arm:** sample from **26 permitted combinations**, mixing prefixes, role frames and suffixes.
- Both schedules use 70% new extraction examples, 10% original QA rehearsal, 10% copying rehearsal and 10% original language rehearsal.
- Model selection: higher *validation* extraction accuracy, while old QA accuracy falls by at most 10 percentage points per skill, copying validation by at most 10 percentage points and old language validation loss rises by at most 0.15. Rejected checkpoints are not promoted.

**Important confound:** equal SGD steps/batch sizes do **not** guarantee identical training token counts, sentence lengths, or unique-example diversity. Thus a comparison favors *broader structural training diversity*, not an independently discovered grammar mechanism or a measured compute-efficiency advantage.

## Corrected results

The initial pilot was excluded from the final analysis after detecting that one held-out complete combination had appeared in an earlier model's training lineage. The split generator was corrected **before** the two runs below. The initial pilot reports remain locally archived but should not be mixed with corrected results.

| Training/data seed | Original V0.7 | Restricted control | Component-diverse V0.8 |
|---|---:|---:|---:|
| **808** | 150/704 (21.3%) | 236/704 (33.5%) | **497/704 (70.6%)** |
| **809** | 73/704 (10.4%) | 211/704 (30.0%) | **508/704 (72.2%)** |
| **Combined test predictions** | 223/1,408 (15.8%) | 447/1,408 (31.7%) | **1,005/1,408 (71.4%)** |

The combined row is **not a sample-size claim**: questions are correlated within each seed, and lexemes between the two random seeds may overlap. It summarizes predictions, not independent test entities.

### Checkpoint selection and retention

| Metric | Seed 808 component-diverse | Seed 809 component-diverse |
|---|---:|---:|
| Selected step | 400 | 400 |
| Correct held-out *validation* answers | 425/704 | 513/704 |
| Original QA final test | **24/24** | **24/24** |
| Earlier copying final test | **89/90** | **89/90** |
| Language-validation loss at selected checkpoint | **0.25494** | **0.24706** |

At step 600, neither component-diverse run was promoted: one failed the copying regression budget and the other failed the old-QA regression budget. **This validates why we preserve earlier skills when selecting checkpoints.**

### Reproducibility

~~~bash
python -m pytest -q
python -m mentra.compositional_curriculum --steps 600 --eval-every 200 --batch-size 16 --seed 808 --dataset-seed 808 --output-dir checkpoints/seed808 --report reports/compositional_v0.8_seed808.json
python -m mentra.compositional_curriculum --steps 600 --eval-every 200 --batch-size 16 --seed 809 --dataset-seed 809 --output-dir checkpoints/seed809 --report reports/compositional_v0.8_seed809.json
~~~

**57 local automated tests passed.** The tests cover non-overlapping structures and words, prior lineage exclusions, context length, deterministic splits, matched training budgets and end-to-end artifact saving. Original V0.7 SHA-256: `0a4740ac08e25fa8f6cbb8dc61acfae4359f4de4d3b5eba8c8d927743eed2cfe`.

V0.8 compositional checkpoint SHA-256:

- Seed 808: `7e8cbebe24e99bacd3df6dc5cd5c3f3ad438c580ef8935b0041f50973641dde0`
- Seed 809: `5b1cd832807895b7cc68b8ca9a4b9343d28858e80b950dd52774d13597e2f4df`

Complete machine-readable reports and binary weights are in the separately delivered checksum-verified archive, **not** in ordinary Git history.

## Interpretation and decision

**Finding:** Broad structural diversity substantially improved held-out combinations of **previously familiar components** in two small controlled runs, relative to a four-template control. Old QA was retained and copying declined by one out of 90 examples. This is a meaningful narrow result.

**Not established:** Reliable transfer to genuinely unfamiliar syntax components, natural language, reasoning, or adaptive teacher superiority. The source itself had already seen some components, the synthetic grammar and alphabet are tiny, and two seeds are insufficient to establish general performance or statistical significance.

**Decision:** Keep V0.3 as official. Preserve both seed 808 and 809 component-diverse checkpoints as research candidates for the next stage. Do not scale model size or introduce GPU expenses yet.

**Next milestone proposal (V0.9):** hold out *entire component types or linguistic operations* rather than only combinations, and investigate how the small student can handle an unseen structural rule. Include a truly new untouched benchmark, retention gates, and a larger-alphabet sanity check. No new teacher API is required until the scientific method warrants it.
