# Preregistered read-only causal pathway scan (2026-11-27)

**Status:** preregistered before execution. Read-only on accepted `c91a3c2d…`; no training, no
promotion, no change to the main probe's thresholds or the accepted checkpoint.

## Why

The amended probe detected no transfer when patching the queried-subject residual at block outputs
L0–L3, while a validated source-specific control showed that final-position patches do transfer
answers. Those are different locations, so the queried-subject question remains open. The next
bounded step is to find **where** information is causally available, not to repeat the same patch.

## Hypothesis

Subject/chain information reaches the answer through a subset of token positions and layers. A
position-by-layer sweep will reveal transferable residual states even though the queried-subject
position at L0–L3 does not.

## Method

- Build minimal pairs from SHA-verified three-hop TRAIN rows (seed 27182), parsed into roles:
  passage subject `a`, young-category `b`, category `c`, passage superfamily `s`, query group `q`,
  with donor answering `yes` for `s` and recipient answering `no` for a different superfamily.
- Require donor/recipient role spans to have equal token lengths; otherwise skip the pair.
- Patch the complete residual-stream output after block L (L0–L3) at each role:
  `passage_subject`, `category_b`, `category_c`, `passage_superfamily`,
  `query_subject`, `query_group`, `final_prompt_token`.
- Measure donor-following flips (recipient baseline `no` → patched `yes`).
- Controls at each role/layer: sham (recipient's own activation), unrelated donor with a `no`
  answer from a different passage. Prompts use the exact training format with trailing `\n`.

## Fixed gates (declared before running)

- A role/layer needs `N_valid ≥ 40` baseline-correct pairs for any classification.
- Sham ≤0.05 and unrelated ≤0.10 must hold for that role/layer.
- Flip rate ≥0.20 → **candidate causal position**; ≤0.10 → no detectable transfer at that position;
  between → **inconclusive** for that position. No post-hoc band shifting.
- No learning claim, no gate change, no new training objective from this scan alone.

## Amendment 1 — pre-run audit corrections (2026-11-27, before any authorized run)

Recorded before execution; no thresholds or gates are relaxed.
- **Roles are now explicit occurrences**: `category_b_introduction` and
  `category_b_relation_subject` are the first and second mentions of `b`;
  `category_c_relation_object` and `category_c_third_fact_subject` are the first and second mentions
  of `c`. The former coarse `category_b`/`category_c` roles are retired, not silently redefined.
- **All spans are computed against the exact full prompt** passed to `_generate()`, including the
  trailing newline, with BOS offsets and byte-overlap token mapping verified against decoded bytes.
- **Control denominators matter**: sham and unrelated controls each require ≥40 baseline-correct
  pairs, full counters and denominators are archived, and undersized controls can never classify.
- **Provenance is pinned**: the preregistered weights hash `c91a3c2d…`, checkpoint file SHA, loaded
  weights SHA and training-receipt SHAs must all agree; any mismatch aborts.
- **Results are immutable**: unique run directories, atomic writes, no overwrite of prior evidence.
- **Efficiency**: baseline answers are cached per recipient prompt, sham avoids a redundant donor
  capture, and flushed progress plus a preflight estimate are printed. No full run is authorized.

## Decision rule

Report the full role×layer table with valid denominators. If at least one role/layer clears the
candidate gate with both controls passing, name it as the measurable causal pathway to investigate
next. If none does, report that no tested position carries transferable answer information under this
intervention and keep the research question open. Either way, this is an instrument/map result, not
evidence that the student lacks subject→chain knowledge.
