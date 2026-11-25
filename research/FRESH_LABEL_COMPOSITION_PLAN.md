# Pre-registered: fresh-label-per-step composition lesson (2026-11-25, NOT RUN)

Status: **pre-registered design**, not run. Follows the decisive failure of the fixed-vocabulary
novel-label lesson (`NOVEL_LABEL_COMPOSITION_RESULT.md`: sealed 0.4625, held 0.4688; trained pairs
8/8 correct, held labels always "no").

## Evidence that selects this design (2026-11-25)
`HELD_LABEL_AVAILABILITY_PROBE_RESULT.md` rejected the availability/prior hypothesis: string-disjoint
ridge probes scored 0.46–0.52 (≤ shuffle max 0.60–0.69) at every layer, while a row-split control
over the same superfamilies reached 1.000 at L3/final. So the equality code is **label-specific and
unavailable for new strings** — there is nothing for a selector/readout to tap. A training
intervention that teaches a label-invariant comparison is the evidence-supported next step.

## Hypothesis (before running)
The fixed 12-triple pool let the student **memorize label strings** (`NOVEL_LABEL_COMPOSITION_RESULT.md`;
same failure mode as pointer v2, cognigraph #1158: train 1.0 / held 0.00 from a 260-string pool).
If the chain labels are **fresh on every step** — never repeated across the lesson — memorization is
impossible, so any success must come from the structural rule "answer yes iff the queried
superfamily string equals the one stated for this chain's category". This is the v3-style split by
the right unit, applied to labels instead of token IDs.

## Design (smallest change to the failed lesson)
- Parent: accepted `c91a3c2d…`, verified SHA. Gates, optimizer, rehearsal, retention exams unchanged.
- Replace `build_rows` in `scripts/novel_label_lesson.py` with a generator that draws a **new**
  (parent, category, superfamily) triple per anchor from a large deterministic byte-BPE string pool
  using a per-step RNG; each string occurs in at most a few examples. Train and exam pools are
  **disjoint by generated string**, not by hand-picked vocabulary.
- **Generator contract (from `DESIGN_FUTURE_PROOFING.md`, fixed before coding):** (1) build labels
  from trained byte/merge tokens only — never held merge IDs with untrained embeddings; (2) derive
  all labels from a fixed generator seed so sealed exams are reproducible across training seeds;
  (3) fixed string length so a length prior cannot explain success; (4) max-usage bound per string
  and zero train/exam string overlap; (5) full accepted-skill rehearsal and guard exams; (6) never
  change the scorer mid-evaluation. Add a static preflight that asserts (1)–(4) before any CPU run.
- Keep balanced yes/no minimal pairs (identical passage, only the queried superfamily changes),
  hard negatives from the same fresh pool, broken-chain pairs, held-out phrasings, frozen exam seed.
- Examine on a disjoint held string pool; report per-class recall and a shuffled/constant control.
- Static pre-run check: any string frequency in train ≤ small bound; zero train/held overlap.

## Static preflight completed before any CPU run (2026-11-25)
`scripts/novel_label_lesson.py --fresh` adds a deterministic `FreshVocab` (6-letter lowercase = all
trained byte tokens, fixed length, one seed) plus `preflight_fresh` asserting label shape, tokenizer
round-trip, train/held disjointness, unique IDs and balanced yes/no. The exam vocabulary is built
FIRST from frozen `EXAM_SEED=99001`, so exam strings and IDs are identical across training seeds;
train vocabularies exclude all exam strings (verified overlap 0 for seeds 27182/16180/43219).
Static counts: train 2160 (1080/1080), broken 600, sealed 180, held 80, held_sameform 120,
broken_exam 90 — all balanced where balance applies, all IDs unique. A global ID counter was added
because per-group counters collided (caught by the preflight before CPU spend). No gate change.

## Smoke check (2026-11-25, before full run)
100-step `--fresh` smoke: preflight OK; new-skill gates fail as expected (sealed 0.6167, held 0.6875,
held_sameform 0.7167, broken 0.3667), retention intact (two-hop/category 0.9938, agent/patient/
twofact/facts 1.000, abstain 0.9667), letter 4.9433 → 5.0234 (+0.080). Harness valid; a smoke is
not a gate result. Notably held > sealed here (held strings are generated once with a frozen seed
and reused), so the smoke gives no early evidence of the fixed-vocabulary memorization signature.

## FIXED gates (unchanged)
sealed ≥0.95 with per-class ≥0.95; held ≥0.90; broken ≥0.90; all prior retention ≥0.95;
letter Δ ≤+0.40; termination 1.0; ≥2/3 seeds. One decisive seed failure stops the line (as before).
No promotion, no ledger write, `c91a3c2d…` frozen. Notify before the CPU run.

## Cost
Implementation + static checks are cheap; a full 3-seed run is ~3–4 h CPU, one seed at a time.
