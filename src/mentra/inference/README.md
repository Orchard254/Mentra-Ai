# inference subsystem

**Status:** active.  
**Responsibility:** Run standalone student decoding and enforce the public response boundary.

## Six-phase reasoning output

When a checkpoint records exposure to the reasoning curriculum, the public
`generate()` entry point uses the canonical six-phase prompt. The low-level
autoregressive decoder is private to the inference implementation. The complete
trajectory is checked for all six non-empty phase headings in the correct order,
and only the Phase 6 body is returned.

A missing EOS, truncated answer, missing/duplicated/reordered phase, or empty phase
fails closed: no partial trajectory and no intermediate token IDs are returned.
The generation budget defaults to the available context after the prompt, up to
the model's 8,192-token maximum. Non-reasoning checkpoints retain the ordinary
short-form sampler.

The same final-only boundary is used by public development/sealed evaluation
reports. Continuation telemetry suppresses free-form samples for reasoning-exposed
checkpoints. This is an application/API output boundary, not a cryptographic
isolation guarantee or proof that internal model computation is correct. Runtime
behavior still requires verification with a trained reasoning checkpoint.

## Contract tests

- `tests/unit/test_language_inference.py`: phase order, Phase 6 extraction,
  malformed/truncated fail-closed behavior and reasoning-checkpoint routing.
- `tests/unit/test_inference.py`: low-level sampler token and UTF-8 contracts.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create
numbered, dated, temporary or task-specific module names. Domain code only; no
network or file side effects at import time.
