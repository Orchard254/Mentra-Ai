# Mentra AI — Experimental Operating Protocol

## Authorization and sequence
1. Read live `MENTRA_WORKSTATE.json`, the relevant frozen protocol, split and last committed summary **before changes**. Stop at the precise boundary authorized by the owner; no extra arms, training, evaluation, replay, promotion or new curriculum by implication.
2. Write and commit all thresholds, seeds, sets, loss/scoring rules, budgets, stopping rules, controls and decision criteria **before any run**. Changes after seeing outcomes require a new protocol/version, never rewriting the historical one.
3. Use deterministic, programmatic generators and verified split files. **No hand-typed experimental examples or manual post-hoc replacement of failures.** Keep all symbol permutations of held-out sets out of training; enforce the two-period and ambiguity rules.
4. Distinguish evaluation used for checkpoint selection from genuinely sealed independent final testing. Once exposed, an evaluation set must not be advertised as a fresh final.
5. Use the declared student architecture, optimizer, schedules and resource cap. Count examples across **all** batches. Treat `>cap` as right-censored rather than guessing a crossing time.
6. Use `eval()`, `inference_mode()` and last-token next-byte logits. Report 256-way unrestricted accuracy as primary, and alphabet-restricted accuracy separately; never substitute one for the other.
7. Preserve official, qualified research and scratch model lineages separately. Do not overwrite or promote binary checkpoints without a specific validated authorization. GitHub contains minimal reproducible code/protocol/split/results/state; Library contains qualified binary archives, not temporary transfers.

## Mandatory report for every authorized run
- Version; preregistration and source hashes; code/commit, model provenance, seeds, symbols, splits, length ranges, rule/period, optimizer, LR/schedule, batch size, steps, total examples, actual compute where measured.
- Each seed's first threshold crossing or explicit censoring, T1/T2 (and preregistered diagnostics) by length and rule, restricted and unrestricted top-1, memorizer results and limitations, training-loss points and evaluation-learning curves.
- Full paired controls and costs where transfer is tested, preregistered pass/fail decision, individual seed failures, retention and composition separately where tested, and limitations/conflicts.
- Files created/modified, files left unchanged, checkpoint lineage and hashes, and a clear `STOPPED / AWAITING OWNER` state.

## Independent reviewer checklist
- Confirm protocol was committed before training; verify source/data hashes and seed-independent model initialization; check current workstate and absence of unauthorized runs.
- Inspect generator and answer audit for leakage, held-out reverse/rotation overlap, symbol coverage, ambiguity, complete periods, length/context feasibility and correct next-token scoring.
- Recompute per-length totals, memorizer threshold, all-example sample counts, checkpoint selection and pass criteria from raw records; check censored data are not imputed.
- Check matched baselines/streams/optimizer reset, experimental independence, negative results and unequal training budgets; ensure claims do not exceed their evidence.
- Verify sealed final was not used to tune, prior qualified retention is assessed where applicable, and no official/research checkpoints were silently overwritten.
- Raise blocking discrepancies before promotion or follow-on experiment approval.

## Current stop rule
V0.41 is final: **transfer criterion not met**. V0.42 has a **preregistered protocol only**. Do not train until fresh owner authorization.

## 2026-11-06 — Foundation authorization update
Historical V0.42 stop paragraphs above are not edited. Newest owner authorizes only preregistration + zero-step selftest for the foundation; V0.46 final a2 remains INCONCLUSIVE_PRETRAIN. New fixed threshold contract: benchmarks/foundation_v1_thresholds.json and docs/foundation_v1/PROTOCOL.md. All older workflow safeguards preserved. Naive baseline **not** authorized.
