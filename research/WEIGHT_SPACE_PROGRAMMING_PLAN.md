# Weight-space programming track — preregistered first question (2026-11-29)

**Status:** preregistered research track, no execution authorized by this document. It runs
separately from the active margin lesson and never modifies accepted `c91a3c2d…`.

## First research question

Can one genuinely new relational capability be installed into a **copy** of the accepted student's
weights, using only knowledge the student already has, and still retain everything it already
knows?

## Why this question is grounded here

- **SOURCE-VERIFIED**, `BINDING_READOUT_RESULT.md:16`: a frozen-base adapter reached train accuracy
  **0.495**; `BINDING_READOUT_RESULT.md:27`: “frozen states carry subject identity (1.000
  decodable) but not which chain belongs to it.” Abolishing the readout and writing weights does
  not by itself supply a missing relation.
- **STORED CLAIM** (memory:1231, from the same record): the opt-in binding readout failed
  0.4917 held / 0.5031 sanity; base unchanged.
- Existing governed precedent: **SOURCE-VERIFIED**, `src/mentra/training/language.py:150`
  requires `action == 'request_weight_update'`. Directed updates are allowed only with verified
  source/target IDs and bounded steps.

The recent preprints named by the owner make the idea credible but are not evidence for Mentra.
No claim is imported from them.

## Capability chosen for the first test

The mapping is **fixed before measurement**: `reptile → animal`. The test confirms it is absent
from receipt-verified category→superfamily facts. It composes two things the student already
knows: the category fact format, and the `animal` superfamily learned from `mammal`, `bird` and
`amphibian`. It is a new relationship, not a rehearsal of a taught one.

Baseline is measured with `scripts/weight_space_baseline.py` on development-only names, trained and
held phrasings, balanced yes/no. Preregistered screen: the selected mapping must score at most
**0.55** on both phrase sets. If it fails, the stage stops and reports; switching mappings after
seeing the result is forbidden. `mammal → animal` is measured only as an exam-format positive
control, and `fish`/`insect` only as diagnostics — none may be substituted for the selected mapping.

## Stages (declared before any edit)

| Stage | Action |
|---|---|
| Baseline | Record accepted weights SHA and all nine prior-skill scores plus the new-mapping exam. |
| Select | Fix the new mapping and the held-out subjects/phrasings before any inspection. |
| Inspect | Read-only locate where category→superfamily is represented; record layer and pathway evidence. |
| Edit | On a **copy**, apply one explicit, minimal, recorded weight edit. No new parameters, no external memory, no inference-time rule. |
| Test | Score unseen subjects, unseen phrasings, balanced yes/no and same-family hard negatives. |
| Retention | Re-run all nine accepted skills and the parent-letter check. |
| Compare | Score the untouched checkpoint on the same exam; edited checkpoint must win without retention loss. |

## Fixed gates

- New-mapping exam accuracy ≥0.90 on unseen subjects and phrasings; yes/no recall ≥0.95 each.
- All nine prior skills ≥0.95; parent letter-loss increase ≤+0.40.
- Random-mapping edit control (e.g. `reptile → plant`) must fail the same exam.
- The edited checkpoint must be the only source of the answer through the ordinary inference path.
  A lookup table, external memory, rewrite of the exam, or runtime rule is an automatic FAIL.
- ≥2 independently chosen mappings must pass before any general claim; one success is a single
  observation, not a mechanism.

## Read-only inspection stage — preregistered before the baseline result

This stage runs only if the baseline screen passes. It produces no edit and no candidate weights.

- **Capture rule learned from the failed probe:** use the existing final-token, batched, cached
  capture in `scripts/multisubject_probe.py`; never the first token of a multi-token subject.
- **Stimuli:** single-fact prompts with development-only names, balanced true/wrong superfamily
  questions, trained and held phrasings, for verified categories (positive control) and the fixed
  selected category. No superfamily word appears in the statement.
- **Measurements per layer (0–3):** ridge decodability of the asked superfamily from the final
  subject token; shuffle-label control; cross-category transfer (train readout on verified
  categories, test on the selected one); explicit per-layer provenance, class order and subject
  token lengths.
- **Immutable artifact:** timestamped output directory, no overwrite, dependency and tokenizer
  hashes, source and checkpoint hashes.
- **Decision rule:** an edit is considered only if verified categories are decodable at some layer
  (instrument works) while the selected category is not, and the shuffle control stays under the
  measured baseline + 0.05. Otherwise the track stops and records why.

## Boundaries

- `c91a3c2d…` is never edited. Edited weights stay in a separate research directory, outside Git.
- No promotion from an edited checkpoint without a canonical decision and re-verified gates.
- Architecture changes (e.g. an explicitly editable knowledge structure) need separate owner
  direction; this first test edits the existing network only.
- Failures are preserved with their hashes and edit programs; no retry with tuned gates.
- The current 3-seed margin lesson continues unchanged; this track does not depend on its result.
