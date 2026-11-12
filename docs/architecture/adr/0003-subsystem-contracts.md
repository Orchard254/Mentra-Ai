# ADR 0003 — Stable subsystem topology and independently gated mechanisms

**Accepted:** 2026-11-12. **Driver:** owner-directed AI-agent maintainability; follow-up to ADR 0001 clean rebuild.

## Context

Despite a cleaned root, core model, training, datasets, checkpoints and inference lived in flat `src/mentra/` modules. An AI agent can accidentally proliferate numbered files, requiring increasingly expensive refactors and hiding source-of-truth code. The owner explicitly requested folder reservations and per-mechanism tests before scaling coding work.

## Decision

1. Establish **16 responsibility-based subdirectories** with explicit machine-readable `architecture/modules.json` ownership, a README per domain and independent tests for each implemented domain.
2. Move the 9 implemented responsibilities into their stable package paths, preserve the model and tokenizer *byte-identically*, and maintain `mentra` CLI via the tiny stable `mentra.cli` facade. Legacy internal imports of the young unreleased package are intentionally changed; they are **not** a public supported API.
3. Keep 7 research/product domains **reserved, not implemented**: no fake Python modules. When activated, require tested functionality, manifest update and reviewed ADR if the boundary changes.
4. Limit domain source files to 400 physical lines and split by responsibility as they grow. Enforce architecture via tests against new unregistered top-level modules, numbered/temporary filenames, missing domain tests, and accidental teacher/hosted dependencies in inference.
5. Keep tests separate: unit per active domain, integration of native train/resume/inference, architecture contract tests. Do not combine unrelated mechanisms into thousand-line files just to avoid adding a justified purpose-named module.

## Alternatives rejected

- **Generate all hypothetical future Python files now:** speculative empty stubs and imaginary APIs quickly become stale and mislead future coding agents.
- **Keep the flat package and document future directories:** does not address active agents taking shortcuts today.
- **Import all old V0.xx experiments:** restores the exact failure mode we just archived.

## Compatibility and rollback

`mentra doctor|train|generate|inspect|evaluate` and `python -m mentra` stay stable; pre-existing `mentra.model`/`mentra.train` internal imports are replaced with canonical domain imports. The original Transformer code and UTF-8 tokenizer are unmodified Git blobs. Roll back this PR to the pre-move tree if an integration issue is found; trained checkpoint **schemas do not change**. The prior research archive is still at the fixed commit.
