# Pre-registered: complete-recipe fresh-label lesson (2026-11-25, NOT RUN)

Status: **pre-registered**, not run. Supersedes the partial fresh-label design
(`FRESH_LABEL_COMPOSITION_RESULT.md`: sealed 0.8667, held unseen-phrasing 0.725, held-same-form
0.850, broken 0.4444 — gates failed, retention intact).

## Why this is a design, not a patch
The last three lesson attempts each omitted a recipe element and then failed on exactly that element:
fixed-vocab lesson (no label split → memorized labels), fresh-label lesson (only 3 trained templates
→ unseen-phrasing failure; `no`-only broken rows → chain-tracking failure). This plan implements the
**entire** proven recipe (`WORKING_RULES.md` §3, cognigraph #1140, `TRAINING_METHODOLOGY.md` §1) in
one coherent pass, so another failure is informative about the idea rather than about an omission.

## Complete design (all elements required — do not drop one)
1. **Fresh labels**: `FreshVocab` from `scripts/novel_label_lesson.py --fresh` (trained byte tokens,
   fixed length, deterministic, exam vocabulary frozen from `EXAM_SEED`, train/exam disjoint).
2. **Template coverage**: extend from 3 to **8 trained third-fact phrasings**, cover-balanced;
   reserve **2 never-trained phrasings** for the held exam (the category lesson's proven 4+2 ratio).
3. **Balanced broken-chain minimal pairs**: for a broken passage (fact about c2→s2 while a→c1→s1),
   emit BOTH `Is a in the s1 group? → yes.` and `Is a in the s2 group? → no.` with an identical
   passage — so the only discriminating signal is which chain the query follows.
4. **Balanced yes/no minimal pairs** for the main skill (already present), hard negatives from a
   different superfamily string.
5. **Full coverage contract**: three-hop 1500, two-hop 3000, category 1200, 3000 abstain rows,
   every accepted skill in both rehearsal and guard exams; `diagnose_checkpoint --compare` after.
6. **Static preflight**: round-trip, disjointness, fixed length, unique global IDs, balance,
   template counts — before any CPU spend. No scorer change mid-evaluation.

## Static verification completed (2026-11-25, NO training run)
`scripts/novel_label_lesson.py --complete` compiled and its preflight ran standalone:
- `PREFLIGHT OK` — 8 trained templates present, both held-out templates present in held rows,
  all 8400 generated labels round-trip through the frozen tokenizer, distinct-row usage ≤48
  (bound derived from 8 templates × 6), train/exam label overlap 0, all global IDs unique.
- Broken pairs: each passage appears with BOTH `yes.` and `no.` (verified by passage-keyed check).
- Counts: train 4320 (2160/2160), broken 2400 (1200/1200), sealed 480 (240/240),
  held 80 (40/40, unseen phrasings), held-same-form 320 (160/160), broken_exam 480 (240/240).
- Inspected examples: broken passage states the true chain and a distractor chain, with the two
  queries differing only in which superfamily is asked about; held row uses an unseen phrasing
  with fresh labels. The old no-only `build_fresh_broken` is NOT used in this mode.
- Two preflight self-bugs were found and fixed before CPU spend (literal-placeholder template check;
  question included in the passage key). No training started.

## Smoke check (2026-11-25, before full run)
100-step `--complete` smoke: `complete-recipe preflight OK`; new-skill gates fail as expected
(sealed 0.5833, held 0.6375, held-same-form 0.5906, broken 0.4333), retention intact (two-hop 1.000,
category 0.9812, agent/patient/twofact/abstain/facts 1.000), letter 4.9433 → 4.9179. Harness valid;
smoke is not a gate result.

## Correction after review (2026-11-25, commit `ccfbb3b6`)
A review found that `build_fresh_broken_pairs()` looped over the 8 templates but never used
`form`, so broken-chain rows had only fixed wording. A full run had already been launched; it was
**stopped immediately** (no result produced, no checkpoint promoted). The generator now renders
both the true chain and the distractor chain with the selected template; preflight additionally
asserts every one of the 8 templates appears in the broken rows. Static re-verification:
`PREFLIGHT OK after correction`, with sampled broken rows showing `is in` / `belongs to` variants
and paired yes/no on identical passages. Parent re-verified from the ledger as
`V2/comprehension/three-hop-integration` / `c91a3c2d…`; gate thresholds in the script re-read
(sealed 0.95 + per-class, held 0.90, held_sameform 0.90, broken 0.90, retention 0.95, letter 0.40).
**No full training run is active; corrected experiment awaits the go-ahead.**

## FIXED gates (unchanged)
sealed ≥0.95 with per-class ≥0.95; held ≥0.90 (unseen phrasings AND unseen labels);
held-same-form ≥0.90; broken ≥0.90; all prior retention ≥0.95; letter Δ ≤+0.40; ≥2/3 seeds.
One decisive seed failure stops the line. No promotion, no ledger write, `c91a3c2d…` frozen.

## Stop rule / fallback (decided before running)
If this complete recipe still fails, the idea "data diversity alone teaches label-invariant
comparison" is falsified. The next step is **not** a fifth lesson: it is a documented comparison-
structure intervention (e.g. extend the verified position-addressed readout to the equality
decision), with a rationale and fixed gates recorded before implementation. No architecture change
without that record.
