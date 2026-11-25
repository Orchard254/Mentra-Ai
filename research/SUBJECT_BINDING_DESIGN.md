# Pre-registered design: subject-to-relationship binding (2026-11-25, NOT RUN)

Status: **design only.** Approved scope: document the experiment, do not train, do not change the
architecture, do not promote. Follows `FALLBACK_PROBE_COUNTERBALANCED_RESULT.md` (Branch B: equality
code present, final probe 0.877 > shuffle 0.594, control 0.988) and `BROKEN_CHAIN_ERROR_ANALYSIS.md`
(recency strategy: yes 0.917 when true chain is last, 0.333 when it is first).

## 1. How the experiment isolates subject-to-relationship binding
One passage contains **two complete chains** with two different subjects, and the exam asks all four
subject×group combinations. Example (with generated nonce strings):

```
blik is a young wren. The wren is a glide. The glide is in the aerial group.
chom is a young thorn. The thorn is a drift. The drift is in the damp group.
Is blik in the aerial group?  -> yes.
Is blik in the damp group?    -> no.
Is chom in the aerial group?  -> no.
Is chom in the damp group?    -> yes.
```

Both superfamilies are stated, both subjects are named, and every combination occurs. The **only**
information that distinguishes yes from no is which chain belongs to the queried subject. Success
therefore requires binding subject → its own chain; comparing the two labels is already established
and is held constant.

## 2. How shortcuts are prevented
| Shortcut | Prevention |
|---|---|
| Recency ("last group mentioned = yes") | Counterbalance chain-block order: in half the passages chain A is first, in half chain B is first. Also interleave the two chains' facts in half the rows so no block position predicts the answer. |
| Mention ("group appeared anywhere") | Both groups are always mentioned, yet the correct answer differs by subject — mention cannot predict yes/no. |
| Question position / answer priors | Shuffle the four questions per passage; balance yes/no at every question position; report per-class recall and accuracy by (chain order, question position). |
| Lexical familiarity | Subjects, parents, categories and superfamilies are fresh generated strings (trained byte tokens), not curriculum words. |
| Template matching | 8 cover-balanced trained third-fact phrasings; 2 never-trained phrasings reserved for the held exam. |

Sanity control: rows with only one chain (unambiguous) must score ≥0.95 — this shows the format is
understood and isolates binding as the failing component rather than general comprehension.

## 3. Unfamiliar subjects and labels
`FreshVocab` contract (already implemented and statically verified): 6-letter lowercase strings from
the frozen 4096 byte-BPE token space, fixed length, deterministic from one seed; exam vocabulary is
built first from frozen `EXAM_SEED=99001` and is identical across all training seeds; training pools
exclude every exam string; distinct-row usage bound; zero train/exam overlap. Unlike the previous
lessons, **subjects are now generated too** (previously a fixed nonce list), so the exam is unseen
in both subject and label dimensions. Preflight must assert: shape, tokenizer round-trip for all
strings, disjoint pools, balanced answers, counterbalanced chain order and question order, and all
8+2 templates present.

## 4. Protection of accepted skills
Reuse the validated rehearsal: three-hop 1500, two-hop 3000, category 1200, 3000 abstain rows, plus
all canonical early skills; every accepted skill appears in BOTH rehearsal and guard exams
(`TRAINING_METHODOLOGY.md` §1). After any run, `scripts/diagnose_checkpoint.py --compare` must show
no skill below the accepted parent. Accepted `c91a3c2d…` stays frozen; the adapter stays separate;
no ledger write or promotion.

## 5. Fixed gates and stopping conditions
- sealed ≥0.95 with yes-recall ≥0.95 and no-recall ≥0.95.
- held (unseen subjects, labels AND phrasings) ≥0.90; held-same-form ≥0.90.
- **binding exam ≥0.90** (the new decisive gate, balanced per class and per condition).
- sanity single-chain control ≥0.95.
- all prior retention ≥0.95; letter Δ ≤+0.40; termination 1.0; ≥2/3 seeds.
- Stop on any decisive failure; no gate widening, no reframing, no promotion.
- One seed at a time under the CPU budget; notify before any run; owner approval required for a
  multi-hour run. No architecture change without explicit owner direction.

## Implementation + static verification (2026-11-25, commit `2afe9a18`)
Additive `--binding` mode of `scripts/novel_label_lesson.py` implemented:
- Fresh **subjects** and labels from `FreshVocab` (separate subject pools, disjoint from labels and
  from exam strings).
- `build_binding_rows` emits two subjects + two competing chains with all four subject×group
  queries; block vs interleaved arrangements counterbalanced; question order shuffled; family tag
  records arrangement and answer for per-condition scoring.
- `preflight_binding` asserts: shape and tokenizer round-trip for every string, zero train/exam
  overlap, balanced arrangements and yes/no within each, each passage carrying 2 yes + 2 no,
  all 8 trained templates present, unique IDs, and a balanced single-chain sanity set.
- `eval_results.json` now reports `binding_by_arrangement` (block and interleaved separately),
  satisfying the review's requirement that an aggregate cannot hide a positional shortcut.
- Three preflight self-bugs were caught and fixed before CPU spend: subject cursor advanced by 2,
  held templates required inside binding rows, and sanity rows required to be all-yes.

Static run: `BINDING PREFLIGHT OK`; train block 360 / interleaved 360, exam block 120 /
interleaved 120, train/exam string overlap 0. Inspected rows show two chains, four queries, and
correct yes/no labels.

## Review corrections verified (2026-11-25, commit `368d726e`)
The review found four gaps; all are now fixed and re-verified statically:
1. **Interleaved orientation** was fixed (A's facts always first). It is now reversed in half the
   passages. Verified: train block a1first/a2first = 180/180, interleaved = 180/180; exam 60/60
   for each arrangement.
2. **Question-position balance** was not checked. Now each passage uses one of four fixed query
   rotations; verified exactly 90 yes / 90 no at each of the four positions in train, 30/30 in exam
   (random shuffling had produced 81/99 at position 1 — preflight caught it).
3. **Position and chain-order reporting** added to `eval_results.json`:
   `binding_by_arrangement`, `binding_by_position`, `binding_by_chain_order`, each with n, acc,
   yes-recall and no-recall.
4. **Exact four unique queries per passage** now asserted (2 subjects × 2 superfamilies, each
   subject exactly one yes and one no), not merely answer counts.

`BINDING PREFLIGHT OK after review corrections`; train/exam string overlap 0; inspected rows show
correct labels. No training, no architecture change, no promotion.

## Decision
Implementation and static verification complete. **No training run started**, no architecture
change, no promotion, `c91a3c2d…` frozen. The earlier go-ahead was superseded by the review's
"training not authorized until corrected code and evidence are reviewed"; request fresh approval.
