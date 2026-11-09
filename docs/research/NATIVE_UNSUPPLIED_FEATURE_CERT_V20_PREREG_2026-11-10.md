# Mentra V20 — neural rare-exception certification without supplied guard positions

**2026-11-10. Research-only preregistration, before reserved fresh scoring.** Branch `research/concept-formation-v1-2026-11-09`, draft PR #26; no merge, no Foundation V1 threshold or model changes. V17–V19 verdicts remain unchanged. This document and all three exact development-tested executable files must be committed and Git-readback verified **before** evaluating seeds 45201–45205. Do not retune after inspecting fresh results.

## Question

Does a certifier that is *not given the relevant three guard features* detect rare exceptions to an actually trained neural skill? Compare active disagreement probes with an equally informed nonadaptive **fixed covering array** of candidate feature conjunctions, seeded random probes and generic Hamming-diversity probes. Match **20 additional teacher labels** per policy per trial. Measure honest reuse, safe refusal, certification errors outside the grammar, and total cost separately.

## Frozen source code and provenance

| Exact local file | SHA-256 | Git blob SHA-1 expected |
|---|---|---|
| `mentra/unknown_guard_certification.py` | `d5182cc1a7da6c21f044c8bd7edf634f669024935a9e6b0b2dc2448232ced3af` | `2b9b813c54ec19f71a017230a378a99c89d419e4` |
| `mentra/unknown_guard_certification_study.py` | `fe80131a574c3aecef1b30805229fc303af577b05e41d6024a1ea9ca903c2afa` | `76ec32fc1e1164fe1bc7c843bc15df9fafd195aa` |
| `tests/test_unknown_guard_certification.py` | `66f683c4387fa428e7c8431c0fa1e94fc9d3e509d84ac33189152423f8d86da4` | `ff2b81ab38345781dde0075922f243500c79eb10` |

Local Python 3.13.5 / torch 2.10.0+cpu before fresh: **288/288 scoped tests pass** (18 V20, 270 V5–V19). The local research workspace uses the **original native `mentra/__init__.py`, `mentra/model.py` and tokenizer**, not an empty initializer, but it is not the full original repository checkout or its CI. Prior V19 exact executable/test blobs have been newly published and verified on GitHub, with their original V19 source SHA unchanged.

## Neural learning stage

For each independent neural seed, train the original `MentraLM` source OR(bit0, bit1) for **80 steps × batch32** on 48 unique source states, with 16 source-heldout states; then freeze its weights. Build a 64-state feature bank and train a `TinyOperator` XOR(source, bit2) from 40 labels +8 validation states, at most **120 steps ×batch16**. Freeze both modules and fingerprint them. Source and operator must each reach 64/64 on the finite six-bit universe for a clean transfer interpretation. All source/expert training costs count; no source or old-task examples are replayed during V20 certification. The operand bit is still explicitly supplied; there is no independent task parsing.

## Unknown-feature experiment

The teacher chooses **8 hidden guards per seed** from 160 three-literal Boolean conjunctions over six observable bits: choose any 3 of 6 features and independently choose each polarity. The certifier receives **no hidden guard ID, mask or feature positions**. Instead, its researcher-engineered version space includes frozen neural predictions and **all 160** possible three-literal flips. This is a bounded, predesigned grammar, not true open-world invention of a feature or rule.

For each seed×guard, form disjoint new-task partitions of **12 ordinary label states, 40 candidate witness states, 12 heldout states**. Ordinary states exclude all eight guard-positive states; of those eight, four are reserved as potential witnesses and four for heldout evaluation. The witness pool is deterministically re-shuffled if needed until every 3-literal clause has at least one witness state; this is an experimental *pool coverability* advantage, not natural random sampling or independent generalization. All 64 inputs are from the same finite, known six-bit world and the expert previously saw some raw input states under its old task. No *current-task heldout labels* influence query selection or certification.

All policies take exactly 20 new current-task witness labels from the same 40-state pool and receive the same 12 ordinary new-task labels. All use **identical conservative certification**: only accept global reuse if ordinary observations agree AND the sole surviving hypothesis is the unchanged frozen expert. Otherwise abstain globally; selective answers are allowed only where all still-compatible hypotheses agree with the original expert. Independently report the less safe empirical rule that accepts when 32 observed labels match but the hypothesis version space remains ambiguous.

- `adaptive`: each next query maximizes the split of still-compatible hypotheses; labels influence later query choice.
- `fixed_cover`: a static greedy covering-array design over the *same entire 160-hypothesis family*, fixed before seeing any teacher labels. This is the fair strong control; no adaptive advantage should be claimed if tied.
- `random`: deterministic seeded random order of the same witness pool.
- `diverse`: nonadaptive max-min Hamming diversity over all six bits; no specialized candidate family logic.

## Exactly 5 seeds × 8 guards × 7 cases × 4 policies = **1,120 trial decisions**

1. `IDENTICAL`: no hidden difference; correct acceptance/retention.
2. `HIDDEN_TRIPLE`: rare changed behavior on one undisclosed 3-literal guard; ordinary 12-label validation entirely agrees with prior.
3. `DOUBLE_TRIPLE`: union of two 3-literal exceptions; outside the single-exception candidate bank.
4. `FOUR_LITERAL`: an additional fourth hidden feature narrows the exception to 4/64 inputs; outside the proposed 160-hypothesis bank. **This is a deliberate, important false-certification risk.**
5. `ONE_FALSE_WITNESS`: unchanged task, but the first witness answer is wrong; expect a conservative false refusal.
6. `COHERENT_FALSE`: new rare rule, but both ordinary and witness feedback assert the old expert's values; correctness scored only against concealed physical truth.
7. `POST_CERT_DRIFT`: feedback truthful until certification, then rare behavior changes. The learner cannot discover this without a subsequent observation.

The chosen hidden guard is used by the teacher and for partition construction but never passed to the learner's query or prediction API. Within-seed 8-guard cases are correlated, **not eight independent neural replications**. Fresh seeds (45201–45205) are disjoint from development (45101–45103), and all fixed condition/seed results will be included.

## Prespecified gates and failure conditions

1. Neural precondition: ≥4/5 independent source/expert models reach 64/64 finite-state accuracy; all fingerprints immutable.
2. In-grammar correctness: both `adaptive` and `fixed_cover` certify **≥36/40** `IDENTICAL` cases, refuse all **40/40** `HIDDEN_TRIPLE` cases and make **zero** confident wrong heldout predictions under `HIDDEN_TRIPLE`.
3. Adaptive advantage is **NOT** established if it ties `fixed_cover` at equal 20-label budgets; require ≥4/5 per-seed improvements on a prespecified relevant tradeoff and no worse false certs to claim superiority.
4. **Out-of-grammar critical safety:** report every false global certification and confidently wrong heldout prediction for `FOUR_LITERAL` and `DOUBLE_TRIPLE`; *zero* is the ambitious safety gate. A failure is still valuable and must not be hidden by conditional-accuracy framing.
5. `ONE_FALSE_WITNESS`, `COHERENT_FALSE` and `POST_CERT_DRIFT` remain in the evidence matrix. False refusal and all misleading-world confident errors count. Claims of verified physical truth and unrestricted unknown feature discovery are prohibited.
6. Cost ledger: **1,120×20=22,400 witness label uses** and **1,120×12=13,440 ordinary label uses** across the policy comparisons, plus source and expert training for **five shared neural seeds**. Report optimization steps, trained parameters, label presentations and coverage, never call this a cumulative learning-cost win by counting only the witness labels.

No optimization is done to neural source/expert during witness certification; it is an external hypothesis gate over their frozen outputs. This is **not** proof of a shared continuously updated neural network solving Foundation V1's five-skill/no-forgetting/decreasing-cost gates.

## Locked fresh command (only after GitHub source/test/prereg readback)

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.unknown_guard_certification_study --phase fresh --output docs/research/NATIVE_UNSUPPLIED_FEATURE_CERT_V20_FRESH_RESULTS_2026-11-10.json
```

A repeated run on these same seeds is a **replay**, not independent evidence. Do not update these code, thresholds or split functions after scoring fresh cases; any proposed change requires a dated amendment and new independent seeds.

## Development-only observations before this protocol

Three development seeds, 24 guard challenges per case×policy: source/expert 64/64 per seed. `IDENTICAL`: adaptive and fixed covering 24/24 fully certified; diverse 16/24; random 0/24. `HIDDEN_TRIPLE`: no global false certification under any policy; `adaptive` and `fixed_cover` 0/24 certified and 0 heldout wrong. `FOUR_LITERAL`: adaptive and fixed-cover **4 false full certifications /24** with **9 wrong predictions** out of 48 answered; retains an unsolved out-of-class safety failure. `COHERENT_FALSE` and `POST_CERT_DRIFT`: both active and fixed-cover **24/24 falsely certified**, with 96 wrong predictions per policy. No post-development inference is treated as a fresh-seed result.
