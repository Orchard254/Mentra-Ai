# Rehearsal-selector validation — 3-arm experiment design (2026-11-21)

Status: **designed, not implemented**. From a read-only agent design task. Goal: test
whether uncertainty-selected anchor examples preserve old skills as well as full
rehearsal at a fraction of the CPU cost — "learn faster on CPU" with no model change
(contract §142; research/CATASTROPHIC_FORGETTING.md).

## Code facts (verified)
`train()` filters records by training_ids/development_ids and requires exact counts
(language.py:94-105); replay/retention from _continuation must resolve in records
(:160-167); TRAIN must be disjoint from replay_ids; 15% replay budget applies only
when replay_ids non-empty (:242); answer_masked samples batch_size rows/step uniformly;
report exposes new_presented/replay_presented/elapsed_seconds/step. `select()` groups
by family_of() and is read-only (rehearsal_selector.py:67-124).

## Three arms (all from accepted parent 98cec6c3, identical new-skill + step budget)
- **A full rehearsal**: subset = full rehearsal_pool (current approach).
- **B uncertainty anchors**: subset = select(rehearsal_pool, pmodel, ptok, per_family=40,
  uncertain_frac=0.7, seed=42) — the fragile (low-logprob) examples.
- **C random anchors**: subset = uniform_per_family(rehearsal_pool, 40, seed=42) using the
  same family_of() grouping — CONTROL separating selection from volume.

All arms: records IDENTICAL = dedup(load_prior_records + FULL rehearsal_pool + new_train
+ new_exam); keep = seen_ids after id+text dedup; only training_ids differ, so every ID
resolves. Helper: `arm_training_ids(subset, new_train, keep) = tuple(r["id"] for r in
(subset+new_train) if r["id"] in keep)`, assert unique. Origin with replay_ids=(),
retention_ids=prior_dev_ids, parent from accepted(). LanguageOptions(3500 steps, seq 64,
batch 8, lr 1.5e-4, eval_every 350, foundation, letters+sentences, answer_masked,
allow_new_sources_frozen_tokenizer). 15% floor met as a MIX floor (600 anchors vs ~1500
new ≈29%); do NOT switch to replay_ids — that fixes new-exposure/step and erases the
steps-to-target signal.

## New skill (baseline CONFIRMED viable, 2026-11-21)
Three-argument dative "gave" frame: `The A gave the B to the C.` with 3 cue-free prompts
(Who gave the B to the C? / What did the A give to the C? / Who did the A give the B to?)
→ The A. / The B. / The C. Genuinely new (gave/to not in any generator; taught verbs are
chased/kicked/pushed/followed/helped). Baseline probe on accepted parent: overall
**0.183** (agent direction 0.55, theme 0.00, recipient 0.00); 0.15 on unseen DEV nouns;
2-arg "gave" already 1.0 (so the word is processable — the deficit is the 3-arg mapping).
Viable: far below 0.80/0.95. Hold out ALL THREE directions in the exam — an agent-only
exam would be trivially reachable at ~0.55 via the positional shortcut. Require ≥0.95 on
the full 3-direction exam. ~1500 TRAIN triples, 60 exam triples.

## Leak avoidance
Partition triples (A,B,C) disjoint TRAIN/EXAM by combination (share nouns, never reuse a
triple); assert no exam passage text in TRAIN; distinct family/template_family per split;
development_ids from dedup-surviving exam rows; validate_documents rejects residual leaks.

## Gates (fixed pre-run, plan.json + plan_sha256)
New-skill ≥0.95 & term 1.0; EVERY old guard ≥0.95 & term 1.0; RetentionPolicy(+0.40);
term 1.0; exact 98cec6c3 lineage; fresh AdamW; frozen tokenizer; no param change; no
promotion.

## Decision
CONFIRM fragile-example hypothesis iff B passes all gates with ~1/10 A's rehearsal rows
AND B ≥ C on retention (selection beats volume) AND B's steps-to-95% ≤ A's. REFUTE if B
fails any guard, drops >0.02 vs A on any guard, or B≈C (volume alone explains it) —
record negative, keep broad rehearsal, do not widen gates. "Anchors beat A" = bonus.

## Honest cost (contract §142)
Report per arm: rehearsal rows, training_ids count, new_presented/replay_presented,
steps-to-target (earliest checkpoint meeting all gates) vs fixed 3500, elapsed_seconds,
selector scoring wall-clock (B/C one-time). All arms run 3500 steps so total wall-clock
is ~equal; a CPU claim requires a confirm run of B (and C) with total_steps=steps_to_target
and re-scoring — never equate steps-to-target with total cost.

## Unknowns
Exact family count/size of rehearsal_pool; whether 40 anchors/family suffices (sweep
20/40/80 if B fails); parent baseline on dative (probing); availability of prior exam JSONL.

## Status
Designed, not implemented. Pre-registered. Independent of the running byte-decomposition
experiment. Requires the baseline probe verdict before the new-skill choice is final.
