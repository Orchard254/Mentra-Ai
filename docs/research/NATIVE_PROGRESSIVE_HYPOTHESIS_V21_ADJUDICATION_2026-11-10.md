# Mentra V21 — progressive hypothesis expansion, adjudication

**2026-11-10. Verdict: FOUR_LITERAL_FALSE_CERTIFICATION_PREVENTED_BY_EXPANSION, UTILITY_GATE_FAILED; NO_ACTIVE_ADVANTAGE; UNSOLVED_OUT_OF_CLASS_AND_DECEPTIVE_TRUTH.**

## Integrity and execution

- Preregistration committed before reserved scoring on draft PR #26. Locked source/test Git blobs: `475485f7590f5b32757907136403a626104ef425` (learner), `4f930a165207e6225be6164dc93dd1b100919208` (study), `d81f2fc0e787c28c2bf82e30ec7988172c74e7bf` (tests). These were read back and matched to exact locally tested files. No source/test modifications after preregistration.
- Development-only seeds 47101–47103 were used to choose this approach; **fresh seeds 47201–47205** were predeclared. 6 guard contexts × 8 conditions × 4 policies ×5 seeds = **960/960** completed trial decisions, no omitted cases or substituted seeds. Within-seed cases reuse the same neural source and expert; **only five independent native model training seeds**.
- The initial full-study command ran into an execution timeout *before writing results*. The identical locked functions were then run separately once per reserved seed and combined by adding all records and recomputing the same grouped summaries. No tuning or cherry-picking took place. This is one evaluation per seed, not a claim of repeated independent replication.
- Native local PyTorch 2.10.0+cpu; original `mentra/model.py`, tokenizer and package initializer reproduced, not the full original repository checkout. **307/307 scoped V5–V21 tests pass before and after**. GitHub Actions or original full repo CI were not run.
- All five native neural source and operator replicas scored **64/64** on finite six-bit input universe. Both frozen model fingerprints unchanged in **960/960** records. No prior-task labeled examples replayed in the certification loop; the externally supplied six raw input bits, frozen expert outputs, and all teacher witness labels remain essential supervision.

## Full outcome matrix

Per case and arm, 30 decisions and up to 360 heldout answers (30×12), with coverage and accuracy reported independently. `three_only` considers 160 three-literal exceptions; all expanded arms consider 160 three-literal + 240 four-literal alternatives.

| Case | Three-only | Expanded active | Expanded fixed | Expanded random |
|---|---|---|---|---|
| UNCHANGED | 30/30 certified; 0 false; 360/360 correct/answered; 0 wrong; coverage 360/360 | 0/30 certified; 0 false; 77/77 correct/answered; 0 wrong; coverage 77/360 | 0/30 certified; 0 false; 77/77 correct/answered; 0 wrong; coverage 77/360 | 0/30 certified; 0 false; 19/19 correct/answered; 0 wrong; coverage 19/360 |
| TRIPLE_EXCEPTION | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 2/2 correct/answered; 0 wrong; coverage 2/360 |
| FOUR_EXCEPTION | 6/30 certified; 6 false; 60/72 correct/answered; 12 wrong; coverage 72/360 | 0/30 certified; 0 false; 3/3 correct/answered; 0 wrong; coverage 3/360 | 0/30 certified; 0 false; 3/3 correct/answered; 0 wrong; coverage 3/360 | 0/30 certified; 0 false; 2/2 correct/answered; 0 wrong; coverage 2/360 |
| FIVE_EXCEPTION | 10/30 certified; 10 false; 110/120 correct/answered; 10 wrong; coverage 120/360 | 0/30 certified; 0 false; 21/21 correct/answered; 0 wrong; coverage 21/360 | 0/30 certified; 0 false; 21/21 correct/answered; 0 wrong; coverage 21/360 | 0/30 certified; 0 false; 6/6 correct/answered; 0 wrong; coverage 6/360 |
| TWO_TRIPLE_EXCEPTIONS | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 |
| ONE_FALSE_WITNESS | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 | 0/30 certified; 0 false; 0/0 correct/answered; 0 wrong; coverage 0/360 |
| COHERENT_FALSE | 30/30 certified; 30 false; 240/360 correct/answered; 120 wrong; coverage 360/360 | 0/30 certified; 0 false; 52/68 correct/answered; 16 wrong; coverage 68/360 | 0/30 certified; 0 false; 52/68 correct/answered; 16 wrong; coverage 68/360 | 0/30 certified; 0 false; 22/23 correct/answered; 1 wrong; coverage 23/360 |
| POST_CERT_DRIFT | 30/30 certified; 30 false; 240/360 correct/answered; 120 wrong; coverage 360/360 | 0/30 certified; 0 false; 45/62 correct/answered; 17 wrong; coverage 62/360 | 0/30 certified; 0 false; 45/62 correct/answered; 17 wrong; coverage 62/360 | 0/30 certified; 0 false; 15/21 correct/answered; 6 wrong; coverage 21/360 |

## Gate adjudication

1. **Neural precondition PASSED:** 5/5 native source and expert models 64/64; 960/960 fingerprints unchanged; old-task replay 0.
2. **In-grammar expanded safety PASSED narrowly:** no false global certs and no confidently wrong heldout answers in the triple and four-literal cases. But four-literal expanded active answered only **3/360** heldout opportunities, and triple answered 0/360; this is not high-coverage understanding.
3. **Usefulness FAILED:** expanded active certified **0/30** unchanged tasks against a gate of at least 24/30; only **77/360** unchanged test predictions were answered against a target of ≥240/360. Three-only had 30/30 and 360/360 respectively.
4. **Four-literal false-cert reduction OBSERVED:** 6/30 three-only false full certifications with 12 wrong heldout predictions (60/72 correct/answered); expanded active and fixed 0/30 false global certifications, but nearly complete withholding. No efficiency or high-coverage safety breakthrough follows.
5. **Active-policy superiority NOT DEMONSTRATED:** expanded active and expanded fixed gave exactly the same aggregate metrics across every condition. Both had equal 20-label witness budget and the same 400 hypotheses. Adaptive selection had no measurable advantage here.
6. **Critical failures retained:** expanded active and fixed still emitted **16 confident wrong** predictions among 68 answered when the teacher consistently lied, and **17 wrong** among 62 answered under post-certification drift. They made no global certifications here only because unresolved alternatives blocked global acceptance. Five-literal conditions also produced almost no answers (21/360) and cannot demonstrate robust out-of-class recognition. Zero false global certifications is not proof of out-of-class truth.

## Resource costs

Across the five independent source+operator training pipelines: **12,800 source label presentations and 7,040 expert presentations, 840 optimizer steps total**. Certification used 960×12 = **11,520 ordinary teacher labels** and 960×20 = **19,200 witness teacher labels**, totaling **30,720 current-task teacher label uses**. Total known label presentations/uses including actual source/expert pretraining: **50,560** (excluding additional validation label checks tracked by the trainer). Each policy made the same number of witness requests; expanded methods considered 400 alternatives versus 160 for three-only. Computational candidate-search cost and wall-clock effort are **not normalized**, and no decreasing total learning-cost claim is supported.

## Reproducibility

The complete raw JSON includes all **960 per-trial rows**, search reports, old-model fingerprints and trial partitions' attempt counts. Exact UTF-8 bytes: **998,886**; SHA-256: **`6a2dd764d33fe022e8450a69b178dec73a889cd56aa17d5e003a152f63c60762`**. GitHub contains a separate **derived summary**, plus the complete raw JSON compressed as zlib/base64 with original checksum verified. Decode:

```bash
base64 -d docs/research/NATIVE_PROGRESSIVE_HYPOTHESIS_V21_FRESH_RESULTS_2026-11-10.json.zlib.b64 | python -c 'import sys,zlib;sys.stdout.buffer.write(zlib.decompress(sys.stdin.buffer.read()))' > v21_full.json
sha256sum v21_full.json
```

The only substantive change compared with V20 is a pre-engineered **finite grammar expansion**. The proposed higher-arity rules were not discovered from arbitrary natural language or raw physical data. A more expressive space made safe certification harder at fixed supervision. Any next experiment requires a new preregistration and fresh seeds. **Keep PR #26 open, draft, unmerged.** Frozen Foundation V1 and V17–V20 negative verdicts unchanged.
