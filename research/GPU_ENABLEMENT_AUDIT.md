# GPU-enablement audit for Mentra training (2026-11-25)

Owner asked: "gpu saves us time but comes with risk — audit if the risk is worthwhile because it
will save us in the future." This is the audit, grounded in the actual code.

## What the code currently does (verified by reading)
- `LanguageModel` is device-agnostic: RoPE/masks use `x.device` (`modeling/language.py:61-83`). Model
  code itself works on CUDA if tensors are on CUDA.
- `training/language.py` is CPU-bound: `sample_rows`/`windows` produce CPU tensors; the step loop
  (`:244-266`) never calls `.to(device)`; `model(x,y)` therefore runs on CPU even if a GPU exists.
- **Checkpoint contract stores CPU RNG**: `cpu_rng`: `torch.get_rng_state()`, `sampler_rng`,
  `python_rng` (`:284`), and recovery restores them with `torch.set_rng_state` (`:207`). These are
  CPU RNG states by definition.
- **Byte-stable provenance**: `weights_digest` uses `torch.save` of CPU tensors (`
  artifacts/language.py:26-30`); `stable_weights_digest` uses `cpu.numpy().tobytes()`. Checkpoints
  are verified by SHA-256 and engine fingerprint (`:174`).
- `hardware` field is hardcoded `"disposable CPU smoke only"` (`:181`).

## Risk analysis of making training device-aware
To run on GPU I'd need to: add a `device` option to `LanguageOptions`; move `x,y` and `model` to
device each step; make `next_token_metrics`/windows device-aware; and decide how to store/replay RNG.

Risks (concrete, not hypothetical):
1. **Lineage determinism**: CPU and GPU floating-point reduction order differ. A lesson re-run on GPU
   would produce different weights SHA — breaking the exact-checkpoint-acceptance invariant that all
   gates and parent/child hashes depend on. Accepted lineage could not be reproduced on the new path.
2. **RNG/checkpoint format**: `cpu_rng` is a CPU-state tensor; GPU sampling would use CUDA RNG, whose
   state is not stored. Exact recovery (`resume_from`) would silently diverge — a data-integrity bug.
3. **Byte-stable digests**: `weights_digest` assumes CPU tensors; GPU tensors would need explicit
   `.cpu()` to preserve SHA stability — a strict-schema change across `artifacts/language.py`.
4. **Provenance semantics**: `hardware` and engine fingerprint would need GPU-aware values; existing
   accepted checkpoints (CPU hardware field) would be a different regime — comparison/gates could
   be questioned.
5. **Testing burden**: every checkpoint/recovery/retention test would need CPU+GPU variants; the
   322-test suite currently assumes CPU.

## Verdict
**Not worth it for the current test.** The refined matched-cost design is ~80 min CPU
(`TRANSFER_MATCHED_DESIGN_V3.md`), so GPU saves little here. The rewrite touches the most sensitive
invariants in the project — deterministic lineage, RNG recovery, byte-stable SHA, provenance — to
accelerate one 80-minute experiment, with a real risk of invalidating the accepted student's
reproducibility. Rule 3: choose the smallest evidence-supported change; this is a large change with
no evidence it is needed.

**Worth it only as a separate, pre-registered engineering project** if the owner wants faster
lessons long-term: device-aware training with a documented dual-path policy (CPU = canonical
deterministic lineage; GPU = disposable experiments, never promotable), keeping CPU digests/lineage
authoritative. That preserves the invariant while gaining speed for exploration. Not done here.

## Decision
Run the matched-cost test on local CPU after the uncertainty loop finishes. Keep Colab open but
unused for this test. Report to owner: audit says risk outweighs benefit now; propose GPU as a
separate project if desired. `c91a3c2d…` frozen, adapter separate, no promotion.
