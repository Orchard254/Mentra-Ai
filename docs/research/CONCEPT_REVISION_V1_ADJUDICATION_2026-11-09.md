# Mentra: Counterexample-guided Concept Revision V1 — adjudication

**Date:** 2026-11-09. **Outcome:** `PASS_SYNTHETIC_VERSIONED_CONCEPT_REVISION_FEASIBILITY`, not general semantic understanding or a Foundation V1 result.

## Integrity and order

The dated protocol `CONCEPT_REVISION_V1_PREREG_2026-11-09.md`, and the exact learner, teacher-only study, unit tests and CPU runner were committed and verified against their locally executed blobs **before** fresh seeds 12701–12705 were evaluated. Development seeds 12601–12603 were seen and used in developing the four conditions; their outcomes are not confirmation. All 20 fresh runs returned normal results without omitted or failed trials; **no code, rules, thresholds, partitions or model hyperparameters were changed after fresh results were inspected**.

Runtime: Python 3.13.5 standard library, CPU-only. A scoped 48-test suite passed before fresh-run execution; the full original Mentra repository has **not** been cloned/tested in this runtime (its actual `mentra/__init__.py` imports Torch). No neural optimizer, GPU, GitHub Actions run, Foundation threshold change or merge occurred.

## Results

All four conditions were evaluated on each of five fresh seeds; held-out test states were disjoint from the old-concept training, 8 anchors, 48 available adaptive query states, and 2 audit states. Each case scored **54 held-out states**. The old target was originally learned as XOR(learned parity of properties 0,1,2; property3).

| New-world target condition | Revised/revalidated model | Blind old target | Raw-feature scratch learner | Fresh target queries | Adjudication |
|---|---:|---:|---|---|---|
| OR | 270/270 correct/covered | 201/270 correct | 0/270 coverage (abstained) | 7–8 per seed | 5/5 replaced and quarantined old |
| AND | 270/270 | 70/270 | 0/270 coverage | 7–8 | 5/5 replaced |
| IMPLIES | 270/270 | 64/270 | 0/270 coverage | 7–8 | 5/5 replaced |
| UNCHANGED | 270/270 | 270/270 | 0/270 coverage | 7 per seed | 5/5 revalidated old version; **no false quarantine** |
| **TOTAL** | **1,080/1,080** | **605/1,080** | **0/1,080 coverage** | **150 across 20 trials** | **20/20 preregistered cases passed** |

The old target made **335/810** correct predictions on the 15 genuinely changed cases. A scratched four-input grammar received exactly the *same newly queried target labels* per trial, but with only 7–8 observations it did not reach the required confidence/support and **abstained**. This says nothing about its accuracy after a larger scratch-training budget. No 0%-accuracy claim is warranted for zero coverage.

For all 20 cases, previously learned parent and unaffected sibling retained **54/54** held-out predictions each (**1,080/1,080 per prior**). All original learned model fingerprint snapshots remained byte-for-byte unchanged; no prior training examples were replayed. Whenever a stale rule was detected, the guarded registry prevented use of the old target and its dependent child. In the 15 successful revised cases the new target alias was re-enabled, **but the child remained blocked** until separately relearned. In the five unchanged cases the original target was revalidated, without inventing a replacement. All **20/20** adversarial parent-anchor controls blocked target-only repair. Known limitation: the deliberate parent fault was detectable by the *hand-engineered* eight anchor states; this is not general mis-specification detection.

Every accepted revised concept was learned as one learned source plus one observable property, **using a predetermined family of 16 two-input Boolean truth tables**; OR = `1110`, AND = `1000`, and IMPLIES = `1011`, with source `learned_parent` and feature index 3 selected from the broader candidate set. A model may disagree outside this hypothesis family; the two separately held-out audit labels and the all-256-state hypothesis-consensus test cannot rule out *out-of-class semantic error*. No labels from the 54 test states influenced question selection.

## Actual cost ledger

Each **independent condition** trained an old portfolio with **272** separately counted supervised teacher answers: 80 base parent +64 old target +64 unaffected sibling +64 old dependent. The same physical old training states could be used to teach several concepts, but their supervised labels are counted distinctly. Across 20 trials this was **5,440** prior supervised label presentations.

New-room supervision: **16** labels to independently validate the two frozen sources (8 physical states ×2 concept answers), **7–8** new target query labels per trial (150 across all 20), and **2** independent audit labels per trial (40 total). **510** new-room labels total. Total prior + new = **5,950 supervised labels** across 20 independently executed trials, average **297.5 labels/trial**; mean *new target query* cost **7.5 labels/trial** and new labels including source checks/audits **25.5/trial**.

Physical activation count (number of activated binary actions per distinct probed state): **733** across 20 trials, including shared eight-state anchor queries plus new active and audit interventions. Two concept labels about the same physical state do NOT double its action activation count. No source-domain physical sensor calibration is included in this deliberately already-grounded experiment. These facts do not establish physical-cost efficiency relative to a matched alternative, or cumulative resource savings.

## What this proves and does not

**Demonstrated, within the declared environment:** (1) training on earlier concept labels creates reusable abstractions, (2) a later contradictory relationship is identified, (3) an immutable new version is induced from a few fresh teacher answers, (4) unchanged sources retain their behavior, (5) known dependent concepts are quarantined rather than silently reused, and (6) a no-change control is not unnecessarily rewritten. The learner stores finite rule hypotheses, query IDs and counters/digests; no raw old example histories or teacher target-label rows are persisted by the concept repairer. Research records necessarily include teacher-labelled trial traces for auditing.

**Not demonstrated:** new raw sensory property discovery here (grounding was previously investigated separately), natural-language semantics, arbitrary new operators, noisy or dishonest teacher correction, causal validity, global inconsistency detection, learned-knowledge mutation without trusted labels, per-domain computational efficiency, self-sustaining open-world learning, or zero-rehearsal retention within a shared neural parameter set. All 20 tests used the same designed prior portfolio and four designed drift modes with five public seed-specific partitions, not 20 independent task families. The frozen Foundation V1 breakthrough threshold remains untouched and **is not met or adjudicated by this work**.

## Final scientific decision

**Go** on studying *versioned concept revision and dependency quarantine* as a viable research component. **No-go** on calling Mentra's general understanding breakthrough achieved. Next tests should allow uncertain sensor alignment AND wrong concept structure simultaneously, adversarial/noisy teacher responses, independent concept families not in the grammar, and selective descendant rebuilding. The present result establishes a controlled starting point only.

## Reproduction and artifacts

- Run: `bash scripts/run_concept_revision_cpu.sh /tmp/mentra_concept_revision_fresh.json` (note that subsequent reproduction is not independent confirmation).
- Raw file: `CONCEPT_REVISION_V1_FRESH_RESULTS_2026-11-09.json`, SHA-256 `8284f035273fb2b01bc526c479ccfc898a7b387e876746f6736f3a3d64e6da88`.
- Locked code hash SHA-256 in prereg, tests `tests/test_concept_revision.py`, and exact per-trial data and selection traces in raw JSON.
