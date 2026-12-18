# Mentra working memory — operational pointer

**Updated 2026-11-24.** This is intentionally a SMALL pointer file, not a full scratchpad.
The detailed scratchpad was retired because it went stale; durable state now lives in the
places below. Do not grow this file — update the authoritative records instead.

## Read first
- **Working rules:** `docs/engineering/WORKING_RULES.md` (six owner rules, experiment hygiene,
  debug-not-blame, cross-domain reasoning, governance). Read before designing experiments.
- **Accepted student (authoritative):** `output/academy/ledger/accepted.json` — always READ and
  verify SHA; never assume from any doc. Last verified on `main` at `e85c239`: `output/character-cvc-assembly-v1/seed-42/step-00000720.pt`, weights `cd29634d…`, checkpoint `3269dfed…`, `accepted_development`; use `accepted()` and the ledger for runtime truth.
- **Active/closed research lines:** `research/V2_RESEARCH_STATUS.md`.
- **Consolidated evidence:** `research/V2_LEARNING_REPORT.md`.
- **Immutable archive:** `research/INDEX.md` (historical source of truth).

## Why this file is kept minimal
Cognigraph memory was available, went unavailable repeatedly during 2026-11-24, and at one point
held stale facts ("teaching has not started") that had to be superseded. A git-tracked pointer is
deterministic and survives outages/context resets; memory writes are best-effort, not authoritative.
Historical `WORKING_MEMORY.md` content (older findings) remains in git history and in `research/`.

## Note
References to `WORKING_MEMORY.md` §8e in older research docs (`BUG_HUNT_2026_11_21.md`,
`research/role-probe/READOUT_ALIGNMENT_PLAN.md`) point to archived history, retrievable via git.
