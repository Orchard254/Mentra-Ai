# datasets/ — what lives where

**Two zones, one honest rule:** curricula belong in `curricula/`; everything
else here is not curriculum. See `curricula/README.md` for the rules and
`docs/operations/DATASETS.md` + `dataset-catalog.json` for the full inventory,
hashes, sizes and git state of every unit (refreshed after the 2026-11-17
consolidation).

## Zone 1 — curriculum (`curricula/`)

Verified, ordered lesson sequences with splits, receipts and preregistered
gates: the Mentra Reasoning Primitives foundation block (F1–F4), the Academy
English line (toward KICD), and the K0 alphabet exercises (`curricula/k0/`).
**Nothing else belongs here.**

## Zone 2 — supporting material (not curriculum)

| Path | What it is | Status |
|---|---|---|
| `examples/` | Tiny explicit train/validation smoke fixtures (8/6 lines) | Infrastructure fixtures — **never training data** |
| `language/` | `authored.jsonl` — offline V2 development corpus, 29 CC0 original documents; the V2 tokenizer/CLI reference corpus | V2-development corpus |
| `academy/remediation/` | F-series position/comparison remediation package (manifest-pinned) | **Archived V1** — historical reference only; untouchable |

## 2026-11-17 consolidation (owner decision)

`datasets/echo/` and `datasets/numbers/` were deleted at owner direction;
`datasets/academy/k0/` moved into `datasets/curricula/k0/`. All deleted units
are recoverable from git history. Nothing outside this zone was touched.

## Binding cautions

- Sealed examination/probe files anywhere in `datasets/` are read-only.
- `datasets/private/`, `datasets/raw/`, `datasets/cache/` are git-ignored on purpose (see `.gitignore`).
- The frozen 4096-token tokenizer is never refit by anything in this folder.
