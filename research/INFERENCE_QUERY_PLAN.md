# Pre-registered: inference-based query with chance-correct null (2026-11-24)

Status: **pre-registered, NOT RUN.** Fixes two flaws in `LEARNED_QUERY_RESULT.md`:
1. null gate <0.20 was impossible for 3 candidates (chance 0.333) → use chance + margin.
2. question named the answer attribute (lexical shortcut) → use a DIFFERENT word for the query.

## Design (tests a genuine unstated relation, not a lexical match)
Taxonomy bridge the accepted student already represents (`REP_PROBE_V2_RESULT.md`):
- Passage: 3 nonce words, one per superfamily, stated at CATEGORY level:
  `"w0 is a mammal. w1 is a tree. w2 is a tool."`
- Question uses the SUPERFAMILY word (never in the passage): `"Which is an animal?"` /
  `"Which is a plant?"` / `"Which is an artifact?"`
- The answer word's distinguishing token (`animal`/`plant`/`artifact`) is NOT in the passage, so a
  lexical match cannot solve it — the projection must bridge category→superfamily (learned relation).
- Train projection W on (question summary → correct statement summary), frozen base; held nonce words
  and held question phrasing; emit via verified readout.

## FIXED gates (pre-registered, before running)
- exact ≥0.95 on ALL 3 seeds; held question form ≥0.90.
- **shuffled null ≤ 0.38** — principled: design chance = 1/3 = 0.333, +0.05 margin. A content-based
  selector with destroyed signal must sit at chance, not below an impossible 0.20.
- constant-position vs measured base rate (~1/3).
- term 1.0; base SHA unchanged; no promotion.
- ALL pass → inference-driven query selection demonstrated in scratch; design proper adapter (no
  promotion). Fail → record negative, debug. No gate widening.

## Cost
~5-10 min CPU scratch. Base `c91a3c2d…` frozen, adapter separate.
