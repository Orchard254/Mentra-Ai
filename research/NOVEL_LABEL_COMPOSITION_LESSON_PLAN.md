# Pre-registered: novel-label composition lesson (2026-11-25, NOT RUN)

Status: **pre-registered learning-based mechanism.** This is a *lesson*, not another read-only
interface. It follows three closed read-only lines: learned-query lookup (≈chance),
unstated-relation retrieval (0.500), and novel-label composition (yes-recall 0.222 vs 1.000 for
trained labels). Those show the student cannot compose unseen label strings **as currently
trained**; this plan tests whether *teaching* that composition closes the gap without harming
existing skills.

## Hypothesis (before running)
The three-hop skill is real but bound to curriculum labels. If the student is trained on
three-fact chains whose category/superfamily labels are novel, with a **held-out set of different
novel labels**, then improvement on the held set would demonstrate learned compositional
generalization rather than memorized label pairs. If it only improves on trained labels, the
mechanism is falsified as generalization.

## Design (smallest evidence-supported change)
- **Parent:** accepted `c91a3c2d…`, verified file + weights SHA, frozen lineage.
- **New skill rows:** exact trained three-hop format
  `{a} is a young {b}. The {b} is a {c}. The {c} is in the {s} group. Is {a} in the {q} group?\n{ans}.`
  with consistent triples from a **train-novel** vocabulary disjoint from the curriculum:
  - parents `wren, thorn, vane, lint, moss, fern`
  - categories `glide, drift, bloom, shard, pulse, tide`
  - superfamilies `aerial, damp, gloss, brine, ember, hollow`
- **Proven recipe (must include — from cognigraph decision #1140 and
  `RELATION_LEARNING_RESEARCH_SYNTHESIS.md`):** guaranteed balanced yes/no **minimal pairs** with an
  identical passage where only the queried superfamily changes; **hard negatives** from a different
  superfamily (not lexical distractors); **cover-balanced templates with at least two held-out
  phrasings** so template coverage is tested, not volume; **broken-chain training pairs**;
  **frozen exam seed `EXAM_SEED=99001` for all training seeds** (per-seed exam regeneration
  confounded earlier results). A lesson with arbitrary/unpaired rows is not this experiment.
- **Held-out exam:** a different, disjoint **held-novel** vocabulary never seen in the lesson:
  parents `sorn, dake, pel, vusk, yent, mori`; categories `flim, grom, pesh, tarrow, vume, zil`;
  superfamilies `zephy, lume, doria, karn, ossen, vay`. Balanced yes/no minimal pairs.
- **Rehearsal (mandatory, from the verified regression):** full three-hop rehearsal plus category,
  two-hop, abstain, and early skills, with the proven **3000 abstain rows** (600 caused an abstention
  regression in earlier work). The first uncertainty loop regressed three-hop to 0.744 specifically
  because three-hop rehearsal was omitted; do not repeat that.
- **Full coverage contract (`docs/engineering/TRAINING_METHODOLOGY.md` §1):** every previously
  accepted skill must appear in BOTH the rehearsal set AND the guard exams. Check the canonical
  inventory (agent, patient, word classes, transformations, construction, paragraph, facts,
  passages, two-fact verify, abstention, greetings, cue-free, G1–G4, category, two-hop, three-hop)
  before running. Run `scripts/diagnose_checkpoint.py` before and after; a narrowed exam suite is
  exactly how past regressions stayed invisible.
- **Optimizer:** same schedule/steps as the accepted three-hop lesson; declare reset policy explicitly.
- 3 seeds; frozen exam seed across all seeds; no ledger write, no promotion. New vocab checked for
  collisions with curriculum labels before running.

## Implementation note (2026-11-25, before running)
`scripts/novel_label_lesson.py` expands the train-novel vocabulary to 12 consistent triples (adds
`quil/flare/solar`, `rost/gale/brisk`, `skep/mire/loamy`, `tram/frost/crisp`, `nent/glint/sheen`,
`pork/dune/arid`) and the nonce entity pool to 30, to reach the proven ~2000+ paired rows. The
held-novel vocabulary stays disjoint and unchanged. Static check before any run: train_new 2160 rows
(1080/1080 yes/no, all unique), sealed 240, held 160, held_sameform 160, broken 1200; zero
entity/label collisions. No gate change.

## Smoke check (2026-11-25, before the full run)
100-step smoke: harness ran end-to-end; new-skill gates FAILED as expected at 100 steps
(sealed 0.6417, held 0.6438, held_sameform 0.6375, broken 0.4833), while retention held
(two-hop 1.000, category 0.9938, agent/patient/facts 1.000, twofact 0.9833, abstain 0.9917;
letter 4.9433 → 4.9133). A smoke is a harness check, **not** a gate result — no gate is reinterpreted.

## FIXED gates (pre-registered, unchanged)
- sealed ≥0.95 with yes-recall ≥0.95 and no-recall ≥0.95.
- **held-novel-label ≥0.90** (the generalization gate — the one that matters).
- broken-chain ≥0.90; all prior-skill retention ≥0.95; letter Δ ≤+0.40; termination 1.0.
- ≥2/3 seeds. Fail → record negative, keep `c91a3c2d…`. No gate widening.

## Cause check before running
Current load: control-prior Stage 1 and uncertainty loop 2 are occupying CPU. Do not start this
lesson until both finish; run under the CPU budget with a single learner at a time.
