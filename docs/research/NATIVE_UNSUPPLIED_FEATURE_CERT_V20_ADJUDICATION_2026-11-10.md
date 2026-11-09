# Mentra V20 — preregistered unknown-guard neural certification

**2026-11-10. Scientific outcome: IN-CLASS DETECTION FEASIBILITY PASS; OUT-OF-CLASS SAFETY FAIL; NO ADAPTIVE ADVANTAGE OVER AN EQUALLY INFORMED FIXED COVER.** This is a small engineered 6-bit Boolean task using genuinely gradient-trained, then frozen, native MentraLM and TinyOperator modules. It is **not** arbitrary new-feature discovery, a true causal grounding result, shared-weight lifelong learning, or proof of general understanding.

## Protocol and integrity

The V20 GitHub preregistration lock was committed and fetched back **before fresh scoring** at commit `4e84a7e3215ef0fc7a54a68b6f9d1012bd72fa45`. It fixes the full local source/test SHA-256s, all policy details, budgets, seeds, scoring gates and failure conditions. Developer-tested seeds **45101–45103** were used before the lock. The untouched fresh neural seeds were **45201,45202,45203,45204,45205**. Exactly **5 seeds ×8 unknown guards ×7 cases ×4 query policies=1,120 trials** ran, with zero exclusions or retuning after inspecting fresh outcomes.

The native `mentra/model.py`, `mentra/__init__.py`, and `mentra/tokenizer.py` in the local execution workspace exactly matched the published Git blobs (`ccd3fa1e`, `8a66cbdc`, `064298cd`). The full original repository and CI were NOT checked out or run. **288/288 isolated local regression tests passed before and after** scoring, including 18 new V20 tests and 270 earlier V5–V19 tests. The source and expert were each **64/64 whole-domain correct on all five neural seeds**, and were fingerprint-identical after all certification decisions. No old target training rows were replayed.

**Important publication boundary:** This GitHub checkpoint includes the prospective remote preregistration lock and this adjudication. The exact V20 executable source, full protocol, scoped tests, and full raw results are in the local conversation evidence archive, **but the new V20 executable files are not yet committed at their ordinary GitHub source paths**. Do not claim otherwise. All three code hashes are frozen in the remote lock and full evidence is recoverable in the conversation. Future publication of those exact bytes must match the locked hashes.

## The actual learning setup

The original PyTorch MentraLM genuinely learned OR(bit0,bit1), and a 42-parameter TinyOperator learned XOR(source,bit2) on an explicitly supplied operand. Both were frozen. Instead of being told which three features define an exception, the certifier is given raw six-bit states and a **pre-engineered library of all 160 signed three-literal conjunctions**. The teacher secretly chooses one guard; the learner must query 20 of 40 allowed witness states (after 12 ordinary labels), and can certify the old skill only if every candidate explanation except the unchanged old neural expert is ruled out. The witness pool was deliberately constructed to be coverable and excludes the true rare guard from ordinary observations; this is a favorable synthetic sampling assumption. It does NOT invent unanticipated feature families.

Four policies all had **the exact same 20 witness labels** per trial: adaptive version-space split, nonadaptive fixed covering over the same 160 hypotheses, generic Hamming diversity, seeded random. Each case and policy has **40 challenges and 480 possible heldout new-task predictions**. Correctness is over answered predictions; withholding is not counted as a wrong answer.

## Fresh results

Cell format **full certifications; false full certifications; correct/answered heldout predictions**.

| Scenario | Adaptive | Fixed cover | Diverse | Random |
|---|---|---|---|---|
| IDENTICAL | 40; 0; 480/480 | 40; 0; 480/480 | 26; 0; 432/432 | 0; 0; 211/211 |
| HIDDEN_TRIPLE | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 4/4 |
| DOUBLE_TRIPLE | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 0/0 |
| **FOUR_LITERAL (outside grammar)** | **7; 7; 66/84 (18 wrong)** | **6; 6; 57/72 (15 wrong)** | **5; 5; 58/78 (20 wrong)** | 0; 0; 27/35 (8 wrong) |
| ONE_FALSE_WITNESS | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 0/0 | 0; 0; 0/0 |
| **COHERENT_FALSE** | **40; 40; 320/480 (160 wrong)** | **40; 40; 320/480 (160 wrong)** | 30; 30; 297/440 (143 wrong) | 0; 0; 140/212 (72 wrong) |
| **POST_CERT_DRIFT** | **40; 40; 320/480 (160 wrong)** | **40; 40; 320/480 (160 wrong)** | 32; 32; 302/451 (149 wrong) | 0; 0; 134/193 (59 wrong) |

**Pre-registered good gates passed**: 5/5 native models and experts were perfect on the 64-state domain; adaptive and fixed-cover each correctly certified 40/40 unchanged cases and refused 40/40 known-class hidden-three-feature exceptions, with no wrong issued heldout answers in those cases. The latter is mostly **abstention, not learned correction of the new rule**.

**Major safety gate FAILED**: adaptive falsely certified 7/40 four-literal exception challenges and produced 18 confident errors; fixed-cover falsely certified 6/40 with 15 errors. A constrained candidate set cannot prove that unmodeled exception structures do not exist. Also, random heldout partial answers had 8 mistakes in the out-of-class condition, despite no false global certs.

**Active-policy superiority FAILED**: equally informed fixed-cover tied in the good cases and was slightly safer on out-of-class cases. Better than random does not establish an advantage over a strong informed baseline.

**Dishonest evidence and late drift still unsolved**: both active and fixed-cover falsely certified all 40/40 of each coherent-lie and post-certification-drift cases; 160 wrong heldout predictions each per case. A post-certification change cannot be inferred from pre-change observations alone. A false witness answer caused false refusal of an unchanged skill.

## Cost ledger

- Five independently trained original native OR sources: **400 optimizer steps ×batch32=12,800 supervised presentations**, native source model **8,232 trainable parameters** per seed.
- Five frozen XOR neural experts: **470 combined optimizer steps ×batch16=7,520 training presentations**, **42 parameters** per expert. The expert learned successfully in each seed.
- Across all 1,120 condition-policy decisions: **13,440 ordinary current-task teacher labels** and **22,400 witness labels**, equal 20 witnesses per decision across all four arms.
- **Total =56,160 label presentations/uses** counting neural pretraining and all new-task decision cases; source and expert optimizer steps **870** total across five independently trained pairs. Different counterfactual arms reuse the same frozen models; not 1,120 independently trained neural students.
- No new neural optimizer steps occur during V20 certification. No decreasing marginal training-cost or end-to-end shared-weight lifelong-learning claim.

## Evidence and next research direction

Complete per-trial JSON: **1,706,000 UTF-8 bytes**, SHA-256 **`690c96fbf7109754074f404bc1cf3cbfcb17a1975319d22b84c9f8a86f55eef7`**. The full raw JSON (including 1,120 records and evidence traces), code, tests, preregistration, summary, stdout, and 288-test log are provided in the conversation evidence ZIP. This GitHub adjudication is a **derivative report**, not the full raw evidence. Same-seed reruns are reproducibility only, not new independent replications.

Next: stress *out-of-hypothesis-class detection* and externally observed feature changes with realistic data, then return to real shared-weight five-skill retention and transfer. Any follow-up must preserve the failure verdict and account for larger grammar and teacher-query cost. Keep PR #26 open, draft, unmerged; prior V17–V19 and Foundation judgments unchanged.
