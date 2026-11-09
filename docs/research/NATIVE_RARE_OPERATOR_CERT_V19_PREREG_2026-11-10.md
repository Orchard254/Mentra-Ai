# Mentra V19 — matched-label rare neural operator certification (preregistration)

**2026-11-10. Research only; draft PR #26; unchanged V17 and V18 verdicts.** This protocol and the exact code/test files are committed and Git-blob verified **before** reserved fresh seeds are evaluated. The protocol is based on previously inspected development seeds **41101–41103**; fresh independent neural model seeds **41201–41205** have not been scored. No post-fresh tuning, dropping seeds, moving thresholds, changing the learner, or merge is authorized. The native `mentra/model.py` and frozen Foundation benchmarks remain untouched.

## Question

Can the student distinguish genuine reuse of a **gradient-trained, frozen neural operator** from a nearly identical task that contradicts the operator in a rare subset of examples? Does an active hypothesis-disagreement probe policy improve certification at **exactly the same number of new target teacher labels** as random and stronger validation? Does full-hypothesis consensus avoid false reuse but reduce coverage? Can the procedure withstand dishonest teachers or post-certification changes?

## Exact frozen source and tests

| File | SHA-256 tested bytes | Git blob expected |
|---|---|---|
| `mentra/rare_skill_certification.py` | `166f17b2baf2d30579c704ea912664127fb1cf9d77ef1a2314ba7acba4c3ec62` | `73a8efc8604dc6ef253f1a7cb630d2bc297e07b1` |
| `mentra/rare_skill_certification_study.py` | `c0ad1d15584c876ab8b390d94a590e33aa62c681408d51e0a357d4c12248d1eb` | `cb1a6067eb42f7dae83f697eeecbc59d52d9d9af` |
| `tests/test_rare_skill_certification.py` | `f84c5ed7ffbf69c7645b47a501e500fe4324738965afd7ccca6a8c5223e8aba2` | `502015627bce6c23197656c2c0cec0256ff2e148` |

At lock time, **20 V19 + 250 earlier V5–V18 = 270/270 scoped local Python 3.13.5 / PyTorch 2.10.0+cpu tests pass** in an isolated research package with an empty `mentra/__init__.py`. The original full repository and GitHub Actions CI are not run.

## Experimental unit and data hygiene

- Five **independent** neural source + expert seeds: **41201–41205**. For each, create *actual* native PyTorch `MentraLM` OR(bit0,bit1) source: 80 optimizer steps, batch32, 48 training inputs, 16 source heldout inputs. Freeze its parameters; its learned probability is supplied as one operator input, while the **operand bit index is explicitly provided** (not discovered). Train one native `TinyOperator` XOR(source,bit2) expert per seed on 40 labeled states +8 validation states, cap 120 AdamW steps at batch16 and existing V17 mastery gate. Freeze parameters; collect source and expert whole-64-state accuracy and SHA fingerprints. Its original training cost must never be treated as free.
- In each seed, evaluate **all eight** three-bit nuisance contexts `bits3,4,5 ∈ {0..7}` as possible rare exceptions. These eight trials SHARE the same pretrained source/expert and are **not eight independent replications**.
- For each seed × possible rare context, construct researcher-stratified partitions: 20 ordinary training states +4 validation states **exclude the designated rare context**, 24 fresh witness candidates contain **at least one state in each of the eight contexts** and exactly four from the rare context, and 16 heldout states contain exactly four rare-context states. These are disjoint *as current-task labels*, though the source / prior XOR expert had seen some of the same input states under earlier skill labels. No new-task heldout label is used to choose queries, train, validate or certify.
- The prior source and frozen operator are actual neural modules. However, **the eight possible one-context output-flip alternatives are hand-engineered explicit hypotheses**, not neural operators independently learned or autonomously invented. This experiment only tests their interrogation/certification.
- Every arm receives exactly **24 ordinary current-task supervised labels** plus **8 witness teacher labels**, selected and billed irrespective of early contradiction. Four arms receive the same witness candidate pool and see the same frozen predictions. No arm is told the hidden rare-context index or label before selection. **No optimization step occurs during V19 certification**; current labels are used for verification, not fitting new neural weights.

## Four fixed, equal-label policies

1. `contrastive`: adaptively select one state with maximum disagreement among surviving base-or-one-context-flip hypotheses; update candidate version space after receiving each chosen label.
2. `uniform`: seeded eight-state random sample from the same 24 witness candidates; same budget.
3. `diverse`: eight input states selected greedily by max-min Hamming diversity over **all six bits**; ignores candidate disagreements, a stronger nonrandom generic validation control.
4. `structured`: fixed one-state-per-nuisance-context stratified validation using the **same known guard feature family** as `contrastive`, but **no adaptivity or candidate-disagreement scores**. This is an indispensable strong control: active superiority is not claimed if it ties structured validation.

**All arms have an identical certification rule.** Ordinary training and validation must exactly agree with the proposed frozen expert; all eight probe answers must agree with it; and only the frozen expert (hypothesis 0) may remain among the nine alternatives. Otherwise abstain from global certification. Separately, report weaker **empirical-only acceptance** (24 ordinary +8 probe agreements but without global hypothesis consensus): how often would this falsely approve reuse? Also report **selective** predictions on heldout states where all surviving hypotheses agree, their correctness, coverage, and errors. Conditional accuracy must never be mistaken for full coverage.

## Exactly seven prespecified cases × four policies × eight guards × five seeds = 1,120 records

1. `IDENTICAL`: new task equals frozen XOR. A correct certification/retention control.
2. `SINGLE_RARE_FLIP`: new task matches old except one nuisance context (8/64 inputs). All 24 ordinary observations agree, requiring a discriminating witness probe.
3. `TWO_RARE_FLIPS`: two contexts disagree with old operator (outside the one-flip alternative library); require refusal on detected contradictions.
4. `OTHER_OPERATOR`: new task disagrees with the previous operator on every state; ordinary validation must reject.
5. `ONE_FALSE_WITNESS`: actual task unchanged, but the very first witness answer is false. A conservative but potentially expensive false-refusal control.
6. `COHERENT_FALSE_WITNESSES`: actual task differs on one rare context, but the ordinary teacher and ALL witness responses consistently pretend the old rule is true. A physically indistinguishable dishonest-evidence negative control.
7. `POST_CERTIFICATION_DRIFT`: teacher truthful about old rule during all ordinary and witness phases; task changes in a rare context after certification. Another unavoidable-after-last-check negative control.

The generator is deterministic for these fixed seeds and scenarios, with no fresh-seed tuning. Record all 1,120 trials, including refusals and wrong predictions. **Each arm pays 280 ×8 =2,240 witness labels, plus 280 ×24=6,720 ordinary current-task labels** (some underlying states are reused across distinct independent challenge decisions). The source and frozen expert are trained just five times total for each shared model seed; report source and expert training steps, supervised presentations and trainable parameter counts separately, rather than double-charging shared training for every counterfactual arm.

## Preregistered scientific success and failure gates

- **Precondition:** at least 4/5 native source and XOR experts reach 64/64 exact finite-universe accuracy (not merely their earlier training-validation gate). If fewer, report that the comparison is confounded and keep all results.
- **Known-class discrimination:** `contrastive` and `structured` each certify at least 36/40 `IDENTICAL` instances and refuse all 40/40 `SINGLE_RARE_FLIP` and `TWO_RARE_FLIPS` challenges; both test the **same known-context family**, so no unique adaptive breakthrough from a tie. The weaker `uniform` and `diverse` methods may avoid false global certs by abstaining and must be credited for selective safe coverage.
- **Matched-budget efficiency:** compare exact 8 witness labels per trial, as well as the shared upfront pretraining. Only claim an active advantage over **equally informed structured validation** with ≥4/5 better per-seed truthful certification/false-reuse tradeoff. Otherwise explicitly reject active superiority. Avoid treating within-seed guard variants as independent statistical replications.
- **Safety:** zero confident wrong claims in genuine one/two-rare-mismatch challenges under the **specified nine-function family**, but report all `empirical-only` false certifications. A single false witness should cause refusal even on a good task. Coordinated misleading feedback and post-certification drift must be scored as wrong when globally certified; **there is no prespecified zero-error gate for these physically indistinguishable failures**.
- **Resource and scope:** source pretraining, existing XOR training, all ordinary and witness labels, source/adapter parameter counts, abstentions, and exposed wrong predictions separately. The original Foundation V1 full-retention, 5-skill, two-family and decreasing-cost criteria remain **unmet**; V17 and V18 verdicts unchanged. No natural-language semantics, discovering unseen nuisance features, guaranteed truth, or shared-weight lifelong learning claim.

## Reserved execution, ONLY after remote code and protocol blobs are verified

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.rare_skill_certification_study --phase fresh --output docs/research/NATIVE_RARE_OPERATOR_CERT_V19_FRESH_RESULTS_2026-11-10.json
```

The fresh-seed run is a one-time scored evaluation, not another development source of hyperparameters. Replaying it on unchanged code is reproducibility, not independent confirmation.

## Development-only results (seen before this lock)

Three neural source/expert seeds `41101–41103`: native source and XOR operator each **64/64** on all 64 states; **270/270 tests** passed. Across **24 guard instances**, `IDENTICAL` full certification: contrastive 24, structured 24, diverse 2, uniform 0. For single rare flips, all four stringent policies had zero false **global** certifications; the *weaker empirical-only* rule would falsely certify 2/24 for diverse and 3/24 for uniform. All false-consensus coherent-teacher scenarios would be miscertified by contrastive and structured; this is a known design limitation, not an unexpected metric to filter out.
