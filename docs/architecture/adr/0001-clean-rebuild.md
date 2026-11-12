# ADR-0001 — Clean maintained foundation with preserved historical research

**Status:** accepted, 2026-11-12

## Context

The original repository grew to 408 tracked files dominated by versioned research scripts, results and benchmark artifacts. It lacked one clearly supported long-term product development path. AI coding agents could easily modify historical protocols while believing they were core production modules.

## Decision

- Preserve the complete original source, reports, benchmark objects and Git history at immutable **commit** `606169f40461ac0fc3e27b7f38beade5edcd1df1`; create convenience `archive/pre-rebuild-2026-11-12` branch. Treat the **commit** as the permanent evidence identity, not an inherently protected branch.
- Rebuild the active tree on a new ordinary descendant commit using `src/mentra/`, `tests/`, `docs/`, `research/`, `agents/`, and focused `.github/` automation.
- Preserve the native Transformer/model tokenizer Git blobs verbatim. **Do not** copy hundreds of outdated experiment modules into the maintained package.
- Keep archived findings accessible through `research/INDEX.md` with links to the fixed revision and exact source report paths.
- All new experiments must keep independent evaluation and weight provenance; any restoration of legacy weights uses separately verified artifact storage.

## Consequences

GitHub's active `main` becomes small and maintainable. The archive's code remains available in Git history and at the fixed commit, but its legacy CLI commands are not compatible with new maintained entry points. This is intentional; no scientific evidence is discarded or reclassified by the migration.

## Alternatives rejected

Mass-move hundreds of versioned modules into `src/mentra` (would preserve confusion); delete old results (destroys provenance); rename third-party pretrained models as Mentra (violates owner's aim); keep adding one-off scripts to root (not scalable for coding agents).
