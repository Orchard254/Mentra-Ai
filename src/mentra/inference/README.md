# inference subsystem

**Status:** active.  
**Responsibility:** Run standalone student decoding and enforce the public response boundary.

## Six-phase reasoning output

When a checkpoint records exposure to the reasoning curriculum, the public
`generate()` entry point uses the canonical six-phase prompt. The six-phase
decoder runs internally; the output gate requires EOS termination, all six
non-empty phase headings in canonical order, and returns only the Phase 6 body.
Malformed or truncated output fails closed with no partial response or
intermediate token IDs.

The generation budget defaults to the available context after the prompt, up to
the model's 8,192-token maximum. The public `sample()` compatibility API remains
available for non-reasoning checkpoints, but its underlying decoder refuses
reasoning-exposed model instances. Only the dedicated Phase 6 path is allowed to
invoke that decoder for a reasoning-exposed checkpoint.

The same final-only boundary is used by public development/sealed evaluation
reports. Continuation telemetry suppresses free-form samples for reasoning-exposed
checkpoints. This is an application/API output boundary, not a cryptographic
isolation guarantee or proof that internal model computation is correct. Runtime
behavior still requires verification with a trained reasoning checkpoint.

## Contract tests

- `tests/unit/test_language_inference.py`: Phase 6 extraction, malformed/truncated
  fail-closed behavior, model marking and reasoning-checkpoint routing.
- `tests/unit/test_inference.py`: non-reasoning sampler compatibility and
  UTF-8/token contracts.

Agents: follow `AGENTS.md` and `docs/architecture/MODULES.md`; do not create
numbered, dated, temporary or task-specific module names. Domain code only; no
network or file side effects at import time.
