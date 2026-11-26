# Auxiliary objective implementation note (2026-11-26, before code)

`LanguageOptions` is a frozen config with an exact optimizer-baseline check (`__post_init__`), and
`train()` is a high-blast-radius function (cognigraph: 13 structural deps, affected test). Adding a
field or changing its loss loop risks the canonical lineage and the affected test.

**Decision:** implement the auxiliary binding objective as a separate, opt-in **research trainer**
module that reuses the validated data/rehearsal helpers and the same optimizer schedule, but adds
the auxiliary CE at the subject position. It does NOT modify `train()` or `LanguageOptions`.
Default lessons remain byte-identical; no new top-level source module (place it in an owned
research script under `scripts/`). This is the smallest reversible change the evidence supports.

Fixed gates and the random-label control remain exactly as pre-registered in
`AUXILIARY_BINDING_OBJECTIVE_PLAN.md`. No promotion; `c91a3c2d…` frozen.
