# Mentra V42 — final prospective adjudication (2026-11-10)

**OVERALL VERDICT: FULL PREREGISTERED CERTIFICATION FAIL.** The compact, position-agnostic neural sidecar learned the bounded six-task affine-composition chain in 4/5 reserved seeds while retaining the prior source model; four trustworthy new feedback labels also repaired one coherent meaning inversion in 4/5 seeds. But **old AGENT source qualification failed in seed 62202 (58/128 versus required >=122/128)** and the matched untrained scratch sidecar was **stronger (5/5)**. Preserve both failures, all older judgments, and keep PR #26 **draft/unmerged**.

## Scientific scope

This experiment uses the exact original native MentraLM hidden stack as a **frozen** 8,232-parameter source, with an externally trained **1,213-parameter position-agnostic residual/shortcut sidecar**, not a second full native Transformer. All four action IDs and binary-toggle assumptions are teacher supplied. The neural sidecar attends over all seven non-query input positions, rather than four preassigned factor token slots. Its new 32x8 token-identity skip pathway may carry all factor learning; the result does **not** show that original AGENT pretraining improved the representation.

The downstream learner does **not learn Boolean operators neurally**. It searches exactly 32 researcher-designed affine GF(2) laws (constant + four factor bits) after eight strategically selected current task labels. The other eight distinct factor-state combinations have **no task-law labels**; however all 16 configurations occur as unlabeled inputs. Their generalization is **within the engineered parity hypothesis family**, not novel raw factors or general language understanding. The tasks are externally indexed AGENT, PATIENT, NEGATION_SWITCH, VERB_SWITCH, TEMPORAL_XOR and COMPOSED_XOR on an eight-noun/four-verb synthetic language.

## Prospective source locks and reproducibility

Pre-fresh protocol committed at **a532d4d9cf6f4644547c121cbce79714da487323**. Before any reserved seed 62201–62205, the experiment code blob **0a2d90dc24689691074e65852d21c5544689c146**, focused test blob **1a6dd77aa7190cacc6ef0d522bd9cc3e1d90c2a2**, original model **ccd3fa1e626a4438bfa4b4417a3b61a0608731ed** and V39/V40/V41 imported files were fetched back from GitHub and matched locally executed bytes. **17/17** targeted tests passed immediately before and after fresh. No fresh seed substitution, hyperparameter editing, or post-hoc rerun of a failed seed was performed. The original complete repository CI was **not** run. Each run has 5 model arms x6 task slots; exactly **25 arm runs /150 stage records** completed.

Full raw five-seed JSON: **85,761 bytes**, SHA-256 **6888d5bc770115fec7f33997001992ee2a22c3bd61bec8cdfa30689b79c336da**. Five individually recorded raw seed JSONs, combined full JSON, scoped test logs, exact source/test files and a separate **read-only verifier** are in the downloadable user evidence archive, **not all raw rows on GitHub**. The GitHub branch contains runnable study source/tests, prereg, compact fresh summary and this adjudication.

## Measured fresh results

Five new tasks x128 held-out rows x5 seeds = **3,200 possible**; report conditional correct/answered/possible, not a misleading standalone percentage.

| Arm | Complete six-task chains | New answers correct/answered/possible | Full four-factor recovery seeds |
|---|---:|---:|---:|
| Pretrained sidecar, old source frozen | **4/5** | **2,944/2,944/3,200** | 4/5 |
| Matched untrained scratch sidecar | **5/5** | **3,200/3,200/3,200** | 5/5 |
| Frozen native, no token skip | 0/5 | 562/768/3,200 | 0/5 |
| Scrambled intervention IDs | 0/5 | 0/0/3,200 (**all abstained**) | 0/5 |
| Privileged true factors | 5/5 | 3,200/3,200/3,200 | Not a learner |

**Failure 1: old AGENT was not mastered.** Prior source held-out accuracy by seed 62201–62205 was **128,58,128,128,128**. Seed **62202** reached only **58/128**, with no two-checkpoint source mastery before the fixed training cap. It remains a completed fresh run, but fails the preregistered >=122/128 source gate. Never count this as qualified forward transfer merely because its sidecar learned downstream rules.

**Failure 2: missing verb-parity factor.** Seed **62204**'s learned verb channel recovered only **72/128** factor bits up to a global sign. VERB_SWITCH and COMPOSED_XOR were therefore withheld entirely (0/128 coverage each); other four laws were 128/128 correct and covered. The pretrained arm thus answered **2,944/3,200** rows, all correct conditional on answering, but **256 were abstentions**. Only **3/5 seeds** jointly qualified the old source **and** mastered all six acquired rules.

**Scratch advantage:** all five scratch sidecars mastered the chain with the *same 512 action-labeled triplets, 300 factor optimizer steps and 8 task labels per law*. The scratch model does not need the 200-step AGENT source pretraining. Consequently **NO FORWARD TRANSFER ADVANTAGE, NO CUMULATIVE COST ADVANTAGE** is established; prior AGENT knowledge may even interfere on the failed pretrained seed. The frozen old native/route snapshots nevertheless remained byte-identical and preserved exactly their pre-factor-training scores, a **structural retention** result, not successful shared native plasticity.

## Label-efficient restricted generalization

Each accepted law requested **8** task labels and tested all 128 new noun-pair examples spanning **eight label-withheld factor configurations**. Across **28** accepted primary law instances, a constrained eight-state exact-factor-state lookup memorizer would cover only **1,898 of 3,584** answers; the engineered affine learner covered **3,584/3,584** and was correct on all answered rows. This shows useful extrapolation inside the supplied hypothesis class, not newly inferred arbitrary semantics or a neural operator-learning breakthrough. A teacher-only out-of-class logical AND challenge was refused in **5/5 primary seeds**, consistent with the deliberate class restriction.

## Semantic drift with trusted evidence

For the four seeds with all six rules learned, silently reversing the meaning of known polarity tokens 4/5 caused **0/1,536** correct on the three affected tasks; unannounced truth changes remain unsafe. The adaptation then consumed exactly **four new, trusted validation examples per seed**, from AGENT and NEGATION_SWITCH only (none from either XOR law), inferred a unique flip of factor channel 2 and recovered **1,536/1,536** held-out answers across NEGATION_SWITCH, TEMPORAL_XOR, COMPOSED_XOR. This is **4/5 successfully tested fresh seeds**. Seed 62204 lacked a complete rule set; the drift routine and unknown-token challenge were not performed on it. Hence the 5/5 unknown-token guard requirement was **NOT VERIFIED** (4/5 actual successful probes). No claims about multiple unknown semantic changes, dishonest teachers, or action-ID drift.

## Full resource and gating ledger

Per pretrained seed: **256 unique AGENT source training records**, 96 old validation labels, **200x32=6,400** source gradient presentations; **512 teacher-labelled action-ID transition triplets** (1,536 sequence views), **300x64=19,200** factor gradient presentations; then at most **6x8=48 distinct new task labels** and **zero task-rule optimizer steps** for the symbolic GF(2) fit. Total primary gradient presentations **25,600** per seed, plus read-only evaluation. Counts exclude repeated validation from gradient presentations but do not hide the source pretraining cost.

Prospectively judged gates:
- Integrity **PASS**; 17/17 targeted local tests, frozen code and seeds.
- AGENT source qualification **FAIL**: 4/5 instead of 5/5 at >=122/128.
- Acquired six-law chain **PASS narrowly**: 4/5, but only 3/5 jointly source-qualified.
- Four factor channels **PASS narrowly**: 4/5, with documented 62204 failure.
- Source retention / no extra full native copy **PASS by isolation**.
- Eight-label rule generalization **PASS only within engineered affine family**.
- Four-feedback-label drift correction **PASS on 4 evaluable seeds**; silent no-feedback meaning change unsafe.
- Unknown-token guard on all five fresh seeds **NOT VERIFIED**: only four actually tested.
- Out-of-family AND refusal **PASS**: 5/5.
- AGENT forward transfer versus scratch **FAIL**.
- **Overall full predeclared certification FAIL.**

## Next distinct research decision — V43

Do **not** tune V42 based on failed reserved seeds and present the results as prospective confirmation. V43 should require source mastery **before transfer can begin**, measure factors and confidence rather than shortcutting to perfect conditional accuracy, ablate the token-identity skip to isolate any native feature benefit, and compare truly new **non-affine** laws using equal-capacity learned neural combiners against scratch. Preserve a hard semantic-drift negative with no trusted evidence. Do not call this broad lifelong-learning or autonomous meaning discovery. Keep PR #26 draft/unmerged and preserve V39–V41 / Foundation decisions.
