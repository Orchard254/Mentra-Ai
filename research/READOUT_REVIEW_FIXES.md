# Review fixes to the wired readout (2026-11-24)

Independent review of commit `ced06eb` raised three verification gaps. All addressed and verified.
Accepted student `c91a3c2d…` byte-identical; adapter still separate, not promoted.

## Finding 1 — COPY interface narrower than its name (CONFIRMED, documented)
`copy_with_readout` takes everything after `COPY ` as the source; it does NOT search an unmarked
passage. Docstring now states this explicitly and points to `SPAN_SELECTION_RESULT.md`
(marked-source copy only; retrieval unsolved). No claim inflation.

## Finding 2 — conditional compatibility checks (FIXED)
`load_readout` now takes `(path, *, model, tokenizer)` and **requires** the adapter's
`parent_weights_sha256` and `tokenizer_sha256` (64-hex validated), verifying them against the
ACTUAL model (`weights_digest`) and tokenizer (`sha256`). Missing or mismatched → hard failure, no
silent fallback. `copy_with_readout` also now mandates a matching parent digest against the model.
Negative test: a corrupted parent hash is rejected — PASS.

## Finding 3 — unit tests vs full application path (VERIFIED)
End-to-end through the real path: strict `load(expected_sha256=...)` → `restore_model` →
`load_readout(model=, tokenizer=)` → `copy_with_readout`. Results (`READOUT_FULL_PATH_RESULT.json`):
- strict load OK; loader verified against actual model+tokenizer;
- no-cue delegation byte-identical to `sample()`;
- held-word copy exact 1.000; mismatched parent rejected; base SHA unchanged; **all_pass true**.
Full suite: **321 passed** (added test for parent-mismatch rejection).

## State
Adapter `output/readout-adapter/readout.pt` unchanged (SHA `53ef7dd8…`); ledger student unchanged.
The capability remains bounded: marked-source, fixed length 6, opt-in; not retrieval, not reasoning.
The next bottleneck is locating information in an unmarked passage — unsolved, with a token-
embedding-matching hypothesis pre-registered (`CROSS_DOMAIN_SPAN_INSPIRATION.md`) but not tested.
