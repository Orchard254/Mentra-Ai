# Concept Revision V1 — source-preserving counterexample-driven belief repair

Date: 2026-11-09. **Prospectively committed before the fresh-seed experiment**; developmental seeds 12601,12602,12603 have already informed the design and must NEVER be called confirmation.

## Research question
Can Mentra, when a once-correct learned concept changes its meaning, reject stale predictions, preserve unrelated prior knowledge, discover the new rule from bounded fresh evidence, and avoid a false repair when the concept has not changed?

**Scope:** finite eight-property Boolean synthetic environment, stable and already-grounded action identity. Correct preexisting base/sibling concepts and a researcher-designed two-input composition grammar are prerequisites. These are structural symbols, NOT autonomous natural-language or physical understanding.

## Locked four conditions
Each fresh seed **12701,12702,12703,12704,12705** executes all four environments, in order OR, AND, IMPLIES, UNCHANGED. Source truth is parity of properties 0,1,2. Existing learned target is XOR(source, property 3), trained under earlier conditions. New teacher labels are:

- OR: `source or b3`,
- AND: `source and b3`,
- IMPLIES: `(not source) or b3`,
- UNCHANGED: `source != b3`.

All functions are evaluated only in the **teacher-only study**. The learner is not told which rule changed or the correct feature index. It enumerates both verified learned sources × all eight raw properties × all sixteen two-input truth tables, merging behaviorally identical full-domain hypotheses.

The old learned portfolio per seed contains: a base source (parity, 80 old labels), an old target (XOR, 64 old labels), an unaffected sibling (XOR(source,b4), 64 old labels), and a dependent child (XOR(old target,b5), 64 old labels). **272 cumulative old supervised labels PER CONDITION** (conservative: training is repeated separately for each condition, even though within a seed the original state is notionally reusable). All four models must predict every earlier-world state correctly before new environmental evidence.

### State partition (256 unique states)
- Eight public anchor states: empty, singleton b0–b4, and pairs (b0,b1), (b1,b2). The system gets **two trusted concept labels per state** to check both supposedly stable sources. These probes intentionally include paired evidence capable of refuting a parent changing from XOR to OR. This diagnostic set was hand-designed after development; no confirmation claim.
- Remaining states independently SHA-256 ranked per seed: 80 previous source training states, 64 previous target/sibling/dependent training states, 48 newly allowed target probe states, 2 final audit states, **54 held-out states**. All sets are disjoint as physical states; previous labels for multiple concepts on the same old state are separately counted.
- No new target model sees held-out outcomes, study teacher functions, split membership, or old task labels. Prior learned sources can predict across unlabeled states as permitted.

### Learner and intervention costs
- First check the two stable frozen sources with **16 trusted labels** across eight physical configurations. Any contradiction must **fail closed**: do not attempt target-only repair.
- Use an adaptive query schedule maximizing the worst-case number of eliminated candidate functions over the remaining 48 public probe configurations; tie-break by fewer simultaneous activated actions. Limit **24** new target labels. Retain a bounded finite candidate set and an incremental digest, not old target examples or new labeled rows.
- Once every remaining model is functionally identical over ALL 256 unlabeled states, require at least 4 target labels, **two independent audit labels** on states never used for training or selection, and an observed contradiction with the old target to accept a *new* version. When all-source outputs remain consistent, audits instead revalidate the existing frozen target. Never silently promote an unchanged dependent child: it requires its own revalidation/relearning.
- A guarded registry blocks stale target and descendants after a contradiction and redirects only the repaired target alias after independent audit. Old immutable snapshots remain for evidence/baseline comparison, not application prediction. If source guard or audit fails or version space remains ambiguous, **abstain**.
- Report per task: actual labels (272 old +16 anchor + up to 24 query +2 audit), physical activations (an action set with n actions costs n, two concept questions on same physical anchor need only one physical configuration), coverage/correctness, old model accuracy, same-query raw 4-way scratch coverage (without previous concepts), frozen fingerprints, source-poison guard, and old descendant quarantine.

## Preregistered decision rule
Each of **15 changed-rule cases** must (a) detect old-target conflict, (b) identify one whole-domain supported replacement, (c) pass both independent audits, (d) score **54/54** held-out with complete coverage, and (e) quarantine the dependent and preserve both unaffected sources (54/54 each). All **5 unchanged** cases must NOT incorrectly quarantine the old concept, must successfully revalidate it using the audit, and score **54/54**. All 20 malicious-parent-label controls must refuse target-only repair. Any one failure -> FAIL. For feasibility, target query labels must be **≤16** each (even though hard cap is 24); if exceeded -> NO-GO. No post hoc seed deletion, schedule change, model edits, or tuning.

**No sealed confirmations**: seeds are fresh relative to development but public and available in the repo. Label accuracy is conditional on trusted teacher supervision, fixed ontology, a chosen family of changed laws, and strict finite-domain assumptions. Do NOT call this general semantic breakthrough or zero-rehearsal neural lifelong learning.

## Exact source/integrity locks before fresh runs
- `mentra/concept_revision.py`: SHA256 `11a3d7710c9cbc70e6029ac167d0d8e13023fca7e8cefd8dbcce4a54b5983785`
- `mentra/concept_revision_study.py`: SHA256 `cc8c8c97dec7f576103f879ad0f78a27990c981697af7688e6ade87183cf1a92`
- `tests/test_concept_revision.py`: SHA256 `000d54546c56049cc807833c7603f9b0947abaa9872cb5090a7197edb415ed6e`
- Existing Foundation thresholds blob must remain SHA-1 `9e29c876ec584a629da3aa2fc056b532be0d47bf`.
- Preflight: 15/15 new unit tests pass. Combined scoped grounding/drift/active-probing/revision: 48/48 pass, Python 3.13.5, local CPU. The **full original repository** has not been checked out in this runtime. Do not trigger GitHub Actions, neural training, or any Foundation V1 baseline.

## Abort policy
A source hash mismatch, incomplete committed protocol, source mutation, result-file error, incomplete trials, or evaluator leakage is reported as a deviation; don't silently adjust and rerun using the same fresh seeds. After fresh seeds, report every result including negative and caveats, and archive the complete raw output. PR remains draft and unmerged.
