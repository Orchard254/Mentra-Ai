# Synthesis: why category-relation failed, and whether to continue (2026-11-23)

Four research agents (2 local audits, 2 literature) + a read-only fixed-exam rescore. Accepted
student remains `98cec6c3…` (rollback stands). No training run from this research.

## Convergent diagnosis (all four sources agree)
The category relation was **partially learned but did not transfer to unseen phrasings**. Evidence:
- Fixed-exam rescore (`FIXED_EXAM_RESCORE.md`): held-template accuracy 0.835–0.873 in ALL 3 seeds
  (< 0.90 gate). This is the one gate every seed fails even with a fixed exam — the failure is
  real, not exam-seed variance. Seed 27182 even passes sealed per-class (no-recall 0.9636).
- Failure is specifically the NEGATIVE class under unseen forms (held-template no-recall 0.80–0.83).
  This is the "no answered yes" shortcut that Mentra's OWN accepted lessons broke with minimal pairs.

## Root cause supported by BOTH literature and project history
1. **Template coverage, not capacity.** Patel ACL'22 (arXiv:2203.07402): small transformers with
   skewed template frequencies fail generalization despite ~100% random-split accuracy; many
   distinct primitives each with multiple uses succeed. CFQ (Keysers ICLR'20): compound divergence
   predicts failure. LeCat (arXiv:2611.18419): verbatim repetition memorizes the base rule
   (0.90) without flexible transfer (0.03); diverse phrasings are more robust. The lesson used
   3 trained templates, 2 never-trained, with a skewed/rare coverage and only 800 unpaired rows.
2. **Positive-class shortcut / missing hard negatives.** Yes-bias is a documented, fixable
   phenomenon; explicit hard negatives and balanced paired rows are standard practice. The
   lesson's "no" examples were different-category distractors answerable by lexical comparison —
   weak negatives. Project history: accepted lessons used 6,000–8,000 guaranteed *paired* rows;
   `TRAINING_METHODOLOGY.md`: "minimal pairs beat more steps."
3. **Project has never demonstrated multi-seed or per-class acceptance.** Local history agent:
   no accepted V2 lesson passed a per-class or multi-seed gate; "fresh-seed 97.5%" meant fresh
   EXAM rows, not training seeds. Archive: V0.18 7/8 same-format but 0/8 changed-format; V0.4a
   untrained wordings 38.1%→28.6%. Format transfer has never worked here via more steps.
4. **Implementation caveats (not root cause):** exams regenerated per training seed (now corrected
   by the fixed-exam rescore); script gates weaker than plan (0.90 recall, ignores templates);
   frog→"amphibian" outside CATEGORIES (twohop probe only). None invalidate the core finding.

## Verdict on continuing
**A cheap, evidence-backed next attempt is justified — but it is NOT a guarantee, and it must be
pre-registered with fixed gates.** The failure mode is now specific (negative-class transfer to
unseen templates) and there are convergent, cheap interventions:
- guaranteed balanced yes/no **minimal pairs** on every trained template (project's own proven method),
- **template-diverse phrasing coverage** at fixed token budget (literature + LeCat),
- keep full rehearsal + retention, **hard negatives**, and a frozen exam with per-class +
  ≥2-of-3-seed gates (the gate the promotion lacked).

## Recommended next step (requires owner go-ahead before CPU)
One **rebuilt category-relation lesson** with the design changes above, pre-registered with the
SAME plan gates plus a frozen exam and per-class reporting, 3 seeds. Cost: ~3 × 38 min ≈ 115 min
local CPU. Pre-register before any run; if <2 of 3 seeds pass, record the negative and stop this
line. Do NOT widen gates; do NOT treat untrained-template transfer as a by-product of volume.

## If the owner declines the CPU
Then I cannot responsibly continue this line: the diagnosis is complete, the rollback is correct,
and the remaining honest position is Option A (closed-set scope). Further attempts without the
above design changes are not supported by the evidence.

## Governance
Read-only research: 4 subagents + one read-only rescore. No training, no checkpoint/ledger/src
edit, no gate change. Accepted student `98cec6c3…` verified intact. All findings preserved in
research/. Awaiting owner decision on the rebuilt lesson.
