# Working rules (agent reference) — 2026-11-24

Durable reference for how to work on Mentra. These are the operating rules distilled from owner
directives and from mistakes actually made and corrected in this project. Read this before
designing an experiment or editing source. `AGENTS.md` (governance) and the learning contract
remain authoritative over all of the below.

## 1. The two root rules (owner, always apply)
- **Rule 1 — a working idea can still be wrong.** Code running / gates passing only proves the idea
  works in machine runtime, not that it is correct. Falsify the idea itself. Never claim a capability
  from a passing test alone.
- **Rule 2 — correct the owner's ideas, don't follow them as instructions.** Their ideas SHAPE my
  ideas but do not replace my judgment. If an instruction is wrong, say so and get off that train at
  the next stop. Prioritize what the evidence shows.

## 2. Method (objective's discipline)
1. Understand the problem and form a hypothesis BEFORE writing code.
2. Measure limits with tests the student has never seen (held-out, disjoint, sealed).
3. Prefer changing how it learns over making it bigger/more complex. Smallest change evidence supports.
4. Verify new ability sticks AND old skills survive — not just training loss.
5. Keep accepted lineage intact; CPU budget; no architecture change without real reason + direction.
6. Write down every result, especially failures. A milestone is never the goal.

## 3. Experiment hygiene (learned the hard way)
- **Pre-register fixed gates BEFORE running.** Never widen a gate after seeing results. If a control
  is borderline (e.g. 0.205 vs 0.20 bar), do not relax it — record the honest number.
- **Frozen exam seed for all training seeds.** Per-seed exam regeneration confounded early results
  (category v1); a fixed exam is required for cross-seed comparison.
- **Split by the right unit.** Token-ID split vs string split; held MERGE tokens have untrained
  embeddings and break content-addressed methods; held BYTE tokens are trained. Name the split unit.
- **Controls must be meaningful, not decorative.** Shuffle control at chance is the null; a probe
  whose target is literally in the prompt is INVALID (surface-visible labels → shuffle at ceiling),
  as happened twice (persistence probe, first representation probe). Require real > all shuffled.
- **Constant/baseline controls** for any yes/no or copy task; report per-class recall, not just aggregate.
- **Seed robustness** ≥2 of 3 (we achieved 3/3 on accepted lessons). One seed is never a mechanism.
- **Save raw artifacts**: per-seed samples, eval_results.json, loss curves; preserve negatives.

## 4. Debug failures — don't blame the machine (Rule 6)
A program fails for a REASON; there is no machine limit. Every failure was debuggable:
- pointer v1 mixed → emission possible; v2 memorized strings; v3 content keys shifted on untrained
  embeddings; v4 position-addressed keys worked; span content keys failed twice; cosine improved
  0.14→0.785; full-sequence match 1.0 (preliminary, not accepted until controlled).
- When my own hypothesis fails, retract it explicitly (exposure-bias diagnosis retracted after v2).
- Harness bugs are common: check target-shift, bmm batch shapes, torch.save/load args, imports,
  model type, index math. Validate the harness with a cheap static/smoke check BEFORE a long run.
- Don't cherry-pick a passing seed as a win when the bar requires all.

## 5. Design quality (Rule 3) and cross-domain reasoning (Rule 5)
- Read/understand all relevant files before coding; plan in one coherent pass; avoid revisit bugs.
- Choose the BEST design, not a patch of an old one. Prefer additive/reversible/frozen-base designs
  (frozen-base readout gave zero forgetting by construction and took 4s vs 300s for joint training).
- Use all fields — chemistry (bonds/catalysts), biology (tRNA/enzyme/duplication), neuroscience
  (reconstructive memory/phonological loop), math (change of basis/local frames), physics/geometry
  (airplane lift = structure), pedagogy (decoding vs sight words) — as IDEA GENERATORS. The experiment
  decides; an analogy is not evidence.

## 6. Governance / safety
- `AGENTS.md:48-49`: material architecture changes need documented rationale + explicit owner
  direction. New top-level source modules need ADR + registry (`architecture/modules.json`) + tests;
  prefer adding to an owned file in the domain (e.g. readout went into `inference/language.py`).
- Keep trained binaries out of git (`*.pt` ignored). Adapters/checkpoints referenced by SHA in ledgers
  and result files, not committed as weights.
- Canonical promotion ONLY via `record_decision` with gates re-verified from results — never
  hardcoded `passed: True`. Post-checkpoint: run full suite, verify accepted SHA, refresh Colab handoff.
- Own the reasoning: authorization from owner shapes priorities, does not replace falsification.

## 7. Recording state (avoid re-deriving every session)
- Authoritative accepted student: `output/academy/ledger/accepted.json` — always READ it, never
  assume from docs. Current on `main`: `output/character-cvc-assembly-v1/seed-42/step-00000720.pt`,
  `cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`
  (`checkpoint_sha256=3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248`,
  `accepted_development`; verify `accepted()` + SHA each turn; historical `c91a3c2d…` / `98cec6c3…` / `651ad51b…` notes are not current).
  Canonical note: [`docs/operations/CURRENT_ACCEPTED_CHECKPOINT.md`](../operations/CURRENT_ACCEPTED_CHECKPOINT.md).
- Durable records: `research/V2_RESEARCH_STATUS.md` (active/closed lines), `WORKING_MEMORY.md`
  (operational index), `research/INDEX.md` (immutable archive). Update the status doc at each turn.
- **Cognigraph is an owner-built project** (2026-11-24): intended as my external brain and hands —
  supplies relevant context, file/line impacts, blast radius, and speeds up coding so effort stays
  on learning/reasoning/fact-gathering rather than guessing which lines to change. Its intermittent
  availability is live development, not failure. Use it when available (`memory_get_context`,
  `memory_get_file_context`, `memory_blast_radius`, `memory_prepare_task`, validators) — but keep
  git-tracked repo docs as the deterministic source of truth; memory writes are best-effort.
  For current accepted identity specifically, `accepted.json` + `accepted()` verification wins over docs/memory.

## 8. Known open capabilities (do not claim as met)
- Transfer: unmeasured/negative (V0.45 negative, V0.46-a2 inconclusive, plans unrun).
- Uncertainty-driven learning: one bounded loop only.
- Unmarked-span location: unresolved; 1.0 preliminary not accepted pending controls.
- Readout adapter: separate opt-in marked-source copier, fixed length, not in ledger, not retrieval.
- Emission of unseen answer tokens: mechanism demonstrated in scratch/adapter, not in default
  inference or the accepted student. A milestone is not the goal.
