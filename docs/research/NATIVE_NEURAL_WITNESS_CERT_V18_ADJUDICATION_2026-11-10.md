# Mentra V18 — Neural witness certification final results (2026-11-10)

**Verdict: CONSTRUCTED COUNTEREXAMPLE REJECTION WORKS; NO FRESH-SEED IMPROVEMENT OVER V17; ACTIVE SUPERIORITY NOT ESTABLISHED.**

This is an isolated CPU PyTorch native-MentraLM source experiment using a finite 64-state Boolean task world, not general language understanding or Foundation V1 certification.

## Prospective integrity

Pre-fresh lock committed to PR #26 at b81881e07a0a228803094b35c68a42dd45b5db99 before any reserved seed was evaluated. Source/test SHA-256 bytes and study choices pinned. Development seeds 37101–37103 excluded. All fresh seeds 37201–37205 included once, no tuning or exclusions. Five seeds x three arms x eight task decisions = 120 arm-task instances. The 250 scoped tests (12 V18 +238 earlier) passed both before and after. Full original repo CI and GitHub Actions NOT run.

V17 learner, study, tests and original protocol were backfilled unchanged to ordinary GitHub source paths during V18; their frozen pre-V17 Git blob identities matched. This archival publication does NOT revise V17's failed verdict.

## Five fresh seeds: 560 possible heldout predictions per arm

| Arm | Correct / issued | Coverage | Seven-skill full mastery seeds | Target SGD steps | New witness labels | False eighth-task NAND certifications |
|---|---:|---:|---:|---:|---:|---:|
| V17 train+validation only | 544/544 | 544/560 | 4/5 | 950 | 0 | 0/5 |
| V18 selected four-cell witnesses | 544/544 | 544/560 | 4/5 | 950 | 272 | 0/5 |
| V18 eight random witnesses | 544/544 | 544/560 | 4/5 | 950 | 272 | 0/5 |

Full 112/112 on seeds 37201, 37202, 37204, 37205 for all policies. Seed 37203: all policies failed to train xor_bit2 to the ordinary mastery threshold, answered the other 96/96 correctly, and withheld 16. **Zero extra V18 audit rejections occurred.** Selected vs random, and selected vs unchecked: zero improvements and five exact ties in per-seed coverage and correctness. No safety, accuracy, cost-efficiency or mastery improvement is supported by the five fresh seeds.

## Distinct developmental counterexample

A controlled synthetic wrong-XOR expert passes V17's 24 current-task training/validation examples for an OR relationship because none reveals the discriminating input pair (learned source=1, supplied operand=1). V18 deliberately checks all four input pairs, asks about that case, and correctly refuses reuse. This is a constructed regression test, NOT independent fresh-seed neural evidence. In a separate test, a coherent dishonest answer provider causes the new witness gate to certify the wrong expert anyway. Extra labels are no substitute for authenticated truth.

## Exact accounting

Each policy used 950 target optimizer steps x batch16 = 15,200 target minibatch presentations across five seeds, plus eight skills x24 distinct current-task training/validation labels x five seeds = 960 current-task label checks. Targeted and random each bought another 272 labels; unchecked bought zero. Five 8,232-parameter native source models were actually trained once per seed and shared between arms: 80 steps xbatch32 xfive seeds = **12,800 source label presentations** and 400 source steps total (not triple-counted as if three sources were trained per seed). Standalone deployment of any arm still pays its source cost. Up to three 42-parameter frozen experts (126 expert slots). No earlier target example rows replayed, original source and expert fingerprints unchanged. Structural isolation is not forgetting-free shared-weight learning.

The learner receives an explicitly supplied operand bit and an engineered finite feature space. It does not discover arbitrary skill operators or guarantee truthful labels. It may miss unseen contexts, coherent false answers, unknown features or changes after certification.

## Artifact integrity and publication boundary

Original detailed raw five-seed JSON: **68,960 bytes**, SHA-256 **8d72cf23d23178b2902614b603d4b2e16413ea56b9594d224bce3739c89742ad**. GitHub holds its exact zlib-base64 encoding at docs/research/NATIVE_NEURAL_WITNESS_CERT_V18_FRESH_RESULTS_2026-11-10.json.zlib.b64, verified blob SHA-1 **241448880c5d80fe26c5aecd62a1b342c9b3385c** after correcting a transcription error in the encoded upload; original raw study results and locked source were not changed or rerun for this.

Source, tests, detailed local protocol, fresh raw JSON and logs are in the downloadable V18 research ZIP. **The three V18 Python source/study/test files have now been published at ordinary repository paths, strictly after the preregistered scoring, without modification**. Their Git blobs match the exact pre-fresh locked SHA-1 identities: learner ed2cbcc89979c69369dc13da4f566ff065e22917, study 968e469067725447b6e7233a63ab6bbc5d9eaccb, tests 33a52363dd77b2fc3f1f593f4761396c09ba3b3d. The full original Mentra repository CI still has not run.

**Next research:** prospectively seal a difficult task-pair benchmark with rare distinguishing contexts, new operators and dishonest witnesses; compare adaptive and random verification under matched total new-task label budgets. Keep PR #26 draft and unmerged, and preserve V17/V18 negative findings.
