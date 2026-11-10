# Mentra V27 — program-disagreement witness selection, development (2026-11-10)

**Research only. Development results, not independently replicated.** PR #26 stays draft/unmerged.

## New mechanism

`mentra/program_disagreement.py` adds `ProgramDisagreementPatch` to V26's unchanged `CircuitInventionPatch`. Before the old V24 (401) and V25 (13,133) hypothesis libraries are contradicted, V27 **reuses V26's original query scheduler**. Once both are falsified, V27 ranks unused candidate witness inputs by the predicted disagreement among *still compatible* bottom-up synthesized circuit functions. It uses a bitset index over V26's exact **36,354** circuits, grouped by number of gates, and a prespecified per-cost weighting **(8,4,2,1)**. Score is weighted Gini (p(1-p)) with per-cost normalization; ties go to lower state IDs. Each newly revealed current-task label filters the candidate version-space bitset. The method uses only the 12 ordinary +20 witness labels already budgeted, never sees future request coordinates or labels, and never updates neural weights. The grammar, input bit definitions and confidence rule remain human-engineered.

The V26 and V27 *fixed* policy schedules are identical by implementation. V26 versus V27 *active* may diverge only after both older hypothesis families have become inconsistent. V27 keeps V26's minimum-cost program inference rule and carries over any earlier V25 answer, including incorrect answers. It is **not** a robust disagreement-based safety proof; deterministic tie/weight choices are a research design decision.

## Locally verified development

Three new independent native model seeds **53901–53903**, one gradient-trained source and one frozen trained expert per seed. All 3×(source/expert) reached **64/64** on the finite 64-state domain. Exactly **864 case/arm trial records** = 3 seeds ×6 correlated guards ×12 cases ×4 policies, all with 12 ordinary +20 witness labels and 12 future unseen requests. **88/88 local scoped tests passed** (the existing 73 plus 15 V27 unit/integration tests). This is NOT the full original GitHub repository CI.

| Case (216 possible / arm) | V26 active correct/answered (wrong) | V27 active correct/answered (wrong) |
|---|---|---|
| PARITY3 | 212/212 (0) | **216/216 (0)** |
| PARITY4 | 212/212 (0) | **216/216 (0)** |
| XOR_PAIR_AND | 196/202 (**6**) | **210/216 (6)** |
| UNCHANGED | 200/200 (0) | 200/200 (0) |
| TRIPLE_EXCEPTION | 216/216 (0) | 216/216 (0) |
| TWO_TRIPLE_EXCEPTIONS | 195/195 (0) | 195/195 (0) |
| FIVE_EXCEPTION | 65/72 (**7**) | 65/72 (**7**) |
| PARITY5 / HASHED_RANDOM | 0/0 (0) | 0/0 (0) |
| ONE_FALSE_WITNESS | 0/0 (0) | 0/0 (0) |
| COHERENT_FALSE / POST_CERT_DRIFT | 168/200 (**32**) | 168/200 (32) |

**Interpretation:** active questioning gained **+22 correct answers** over PARITY3+PARITY4+XOR_PAIR_AND, **but did not eliminate any of six existing XOR task errors**. The three pairs of trained native seed scores for XOR were V26 (66,69,61) versus V27 (68,72,70): all 3 improved correct coverage, with unchanged respective wrong counts (4,0,2). This is developmental selection evidence, not validation.

CPU process time for *all* 864 inference trials by arm: V26 active **372.002 ms**, V27 active **879.214 ms** (~2.36×); V26 fixed **325.617 ms**, V27 fixed **338.967 ms**. Label counts unchanged. Source pretraining used 240 optimizer steps/7,680 presentations; experts used (120+80+110)=310 steps/4,960 presentations. Current-label uses 864×32=27,648; full study known 40,288 supervised presentations/uses excluding extra validation. Search/memory overhead is real and remains a cost.

Full UTF-8 development raw JSON **929,687 bytes**, SHA256 **`94ceeb63297f0aeadfd38e4cebae20f712f5643b5a335ab2d6c907ca13122c43`**, saved in conversation evidence artifacts and not falsely claimed to be a repository file.

## Next step

Prospectively lock the *unseen* five independent training seeds **54001–54005**, exact code/test Git blob IDs, gates for XOR task correctness and no additional wrong, parity retention, unknown-rule and dishonest teacher controls, and CPU ratio before running. No code/seed/gate edits after looking at reserved results. The frozen Foundation threshold and prior V17–V26 adjudications must remain unchanged.
