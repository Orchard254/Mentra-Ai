# Mentra V19 — remote preregistration lock (2026-11-10)

**RESEARCH ONLY — NO FRESH SEED SCORED AT TIME OF THIS COMMIT.** Keep PR #26 draft/unmerged and preserve V17/V18 failed verdicts. This is a GitHub lock for the local full protocol and exact local sources, whose complete bytes are supplied separately as conversation artifacts. Executable V19 sources are **not yet stored at their standard repository paths**. The full 10,776-byte protocol is locally saved as `docs/research/NATIVE_RARE_OPERATOR_CERT_V19_PREREG_2026-11-10.md` (SHA-256 `908fe463d814b1b8443449fadd0f14b81049a9cd58249c8f7ebc935dba539f44`).

## Exact source hashes fixed before fresh evaluation

- `mentra/rare_skill_certification.py`: 7,743 bytes; SHA256 `166f17b2baf2d30579c704ea912664127fb1cf9d77ef1a2314ba7acba4c3ec62`; expected Git blob `73a8efc8604dc6ef253f1a7cb630d2bc297e07b1`.
- `mentra/rare_skill_certification_study.py`: 11,545 bytes; SHA256 `c0ad1d15584c876ab8b390d94a590e33aa62c681408d51e0a357d4c12248d1eb`; expected Git blob `cb1a6067eb42f7dae83f697eeecbc59d52d9d9af`.
- `tests/test_rare_skill_certification.py`: 8,348 bytes; SHA256 `f84c5ed7ffbf69c7645b47a501e500fe4324738965afd7ccca6a8c5223e8aba2`; expected Git blob `502015627bce6c23197656c2c0cec0256ff2e148`.

Local CPU Python 3.13.5 / torch 2.10.0+cpu **270/270 isolated tests** passed before fresh scoring (20 new V19 +250 V5–V18). Original full-repository CI and owner Foundation gate not run.

## Experimental protocol

Prospectively reserve **five independent new neural model seeds 41201–41205**; inspected development seeds 41101–41103 excluded. Train genuine frozen MentraLM OR(bit0,bit1) source per seed for 80 steps ×32 and a separately gradient-learned 42-parameter TinyOperator XOR(source, bit2), cap 120 steps ×16, with 40 prior task training +8 validation labels. Record **whole-64-state** accuracy, model hashes, every step and supervised example presentation. The bit2 operand is explicitly provided; no autonomous operand discovery.

For **each of eight possible** known nuisance contexts (bits3,4,5), build disjoint 24 ordinary current-task (20 train +4 validation), 24 witness candidate, 16 heldout input states. Researchers deliberately exclude the designated rare context from ordinary, include four rare states in witness and four in heldout, and ensure every nuisance context occurs in witness. Candidate alternatives are *hand-engineered* hypotheses: current frozen neural output or that output flipped in any one of eight contexts. These eight within-seed contexts share the same trained model and are NOT independent neural replications. No heldout target labels for selection, training, validation or checking.

**Four query policies, equal realized budget:** contrastive adaptive version-space disagreement; uniform seeded random eight; six-bit max-min Hamming-diverse eight; and strong nonadaptive validation structured one-per-known-nuisance-context. ALL request exactly **eight distinct witness labels per trial**, even after a contradiction; each also uses 24 ordinary current-task labels. Require full ordinary agreement **and surviving hypothesis set exactly {base}** to certify the entire function. Report weaker empirical-only eight-match acceptance separately, which can falsely approve an untested rare exception. Report selective per-state predictions only when all compatible hypotheses agree, conditional correctness and coverage separately.

Seven scenarios fixed: `IDENTICAL`, `SINGLE_RARE_FLIP`, `TWO_RARE_FLIPS`, `OTHER_OPERATOR`, `ONE_FALSE_WITNESS`, `COHERENT_FALSE_WITNESSES`, `POST_CERTIFICATION_DRIFT`. Each tests eight rare positions × four policies × five seeds = **1,120 trials total**. Expect physically coherent false labels and post-certification drift to evade even targeted and structured audits. A single false witness may refuse a truly good concept. A completely different operator is an ordinary-validation sanity rejection.

**Gates:** ≥4/5 genuine source and XOR experts reach 64/64 finite-domain accuracy, otherwise mark protocol confounded. Active and structured each must certify ≥36/40 truly identical tasks, reject all 40 single rare and 40 double rare deviations. Any active superiority claim over equally informed structured validation requires ≥4/5 seed-wise benefit at the same eight labels; tie is **NO superiority**. No confident wrong globally certified reuse in honest rare-change cases, but record all intentionally misleading teacher / late drift errors. Count every ordinary teacher label, all eight witness labels, wrong answers, abstentions and shared source/expert training cost, without attributing eight guard repeats to independent replications.

Full fresh evaluation command after this remote lock is verified:

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.rare_skill_certification_study --phase fresh --output docs/research/NATIVE_RARE_OPERATOR_CERT_V19_FRESH_RESULTS_2026-11-10.json
```

Development observations only: native source and XOR expert each reached 64/64 on all three inspected seeds. In 24 development guard challenges, contrastive and structured each certified 24/24 identical tasks; diverse certified 2, random 0. No strict global false certifications occurred in ordinary single-rare challenges, but weak empirical-only acceptance falsely certified 2 diverse and 3 random cases. Coordinated deception remains an explicit negative failure.

These are 64-state Boolean studies with known guard variables, supervised labels, fixed 9-hypothesis grammar and frozen trained neural features, **not** general language understanding, real-world source authentication, new neural weight learning during V19 verification, or certified lifelong learning. V17/V18 adjudications and all existing Foundation files remain unchanged.