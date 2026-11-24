# Capability synthesis — 2026-11-24 end of day

Honest map of what Mentra has demonstrated vs what remains, from recorded evidence only.
Accepted student `c91a3c2d…` (three-hop integration), SHA verified; adapter separate; 321 tests pass.

## Demonstrated with fixed gates
- **Closed-set relationship learning** (accepted, 3/3 seeds each): category relations (5093732c),
  two-hop (5921b1b0), three-hop (c91a3c2d) — unseen nonce entities/phrasings, full retention.
- **Unstated relationship representation** (valid probe, `REP_PROBE_V2_RESULT.md`): held 1.0 all
  layers, shuffle ~chance; target not in passage. Availability, not autonomous use.
- **Unmarked-span location** (`SPAN_LOCATION_CONTROLLED_RESULT.md`): full-sequence cosine over frozen
  embeddings; 3/3 seeds start/exact 1.0, shuffled null ~0.005, with duplicate/context/length controls.
- **Marked-source copy** (`READOUT_ADAPTER_RESULT.md`): neural readout emits held-out token IDs,
  all gates pass, base unchanged, strict parent/tokenizer checks, full-path verified.
- **Combined** (`SELECTOR_READOUT_COMBINED_RESULT.md`, `COMBINED_VARLEN_RESULT.md`): selector +
  readout emits a cued unfamiliar word (variable length 3–6) from an unmarked passage, 3/3 seeds,
  default inference unchanged. Scratch only.

## NOT demonstrated (the long-horizon goal is unmet)
- Integration of retrieval+readout into the model's real inference path (scratch/separate adapter only).
- Choosing WHAT to answer / composing answers with retrieved information.
- Positive learning transfer (unmeasured; plans not run; one flawed cheap stage pending correction).
- Uncertainty-driven learning beyond one bounded loop.
- General-purpose reasoning. A milestone is not the goal.

## Next justified step (design before code)
Pre-register an adapter that exposes the combined selector+readout through the strict inference path
with: retrieval accuracy on natural-language prompts, variable lengths, repeated distractors,
shuffled control, termination, unchanged default inference, and retention of all accepted skills.
Keep base frozen, adapter separate, no promotion from research. Only after that passes should a
ledger/integration decision be considered with owner direction.

## Governance reminder
`AGENTS.md:48-49` — material architecture changes need explicit owner direction. Owner granted full
authorization to pursue the goal; still, do not promote or alter the accepted checkpoint from a
research result. Read the ledger for current accepted student, never docs.
