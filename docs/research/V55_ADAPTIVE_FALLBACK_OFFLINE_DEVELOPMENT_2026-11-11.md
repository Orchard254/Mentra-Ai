# V55 adaptive verifier fallback — reconstructed offline development (2026-11-11)

**Status: DRAFT, NOT MERGED, NOT A BREAKTHROUGH.** This candidate follows the V54 **negative** noisy-oracle result. GitHub Actions is unavailable due to the owner's credit limit. A byte-identical private GitHub checkout and native downstream task benchmark remain pending.

## Why

V54 uses 626 verifier answers across six development calibrations vs 1,128 for V52, but only detects/refuses on signed inconsistency. At 1% simulated independent answer noise, its reconstructed graph refused 467/750 attempts and silently accepted corrupted evidence in 7/750 attempts. V54 also has graph-consistent two-answer corruptions. Do not make V54 the production default.

## Adaptive V55 protocol

1. Obtain the **original** V51 development evidence, plus distinct V54 cross-link answers. Charge every paid query.
2. Run the unchanged V54 fail-closed consistency parser. If all evidence is coherent, accept the fast path.
3. If and only if V54 reports a graph consistency/identifiability failure, emit a **FallbackRequired** request for **two fresh replies to each original verifier claim** (128 additional paid queries for each 64-query calibration). The caller must obtain and provenance-audit these replies before resuming. This code never reads hidden factor states or the heldout answers.
4. Reject missing/extra or malformed repeats. Reject any pair of confirmations that disagree.
5. Replace each original bit by its two agreeing confirmations; discard the V54 challenge bits, then rerun original V51 discovery on repaired original evidence.
6. If the signed graph remains inconsistent or unidentifiable, refuse. No attempt is made to guess the offending query from uncorroborated data.

**Threat model:** at most one corrupted reply in the entire fast-path original+extra pool **and all fallback confirmations are correct and separately acquired**. Under this limited model, clean V54 accepts and any one corrupted bit triggers fallback, whose repaired original record matches the clean original input exactly. Do not extend this to multiple/correlated bad answers or unreliable fallback replies. If the original and V54 challenge bits are wrong in an undetectable graph cut, V55's fast path may silently accept with **no fallback**.

## Development-cost comparison per six clean calibrations

| Mode | Clean path verifier bits | Fallback/verifier budget |
|---|---:|---:|
| V52 published repair baseline | 1,128 | Initial +2 fresh confirmations per bridge |
| V53 reconstructed detection | 626 | Refuse, no repair |
| V54 reconstructed distinct-query detection | 626 | Refuse, no repair |
| **V55 adaptive fast-path** | **626** | Add **128** paid confirmations per calibration that enters fallback |

V55 per-calibration worst-case paid queries = original 64 + V54 extra (36, 40, or 45) + 128 = **228, 232, or 237**. This can exceed V52's corresponding 192, 180, or 192 if fallback is frequently required. Cumulative costs must include retry probability, downstream task training, oracle latency, computation and memory. No net transfer-learning advantage has been demonstrated.

## Actually run locally

Python 3.13.5 and PyTorch 2.10.0+cpu; reconstructed V46–V51 generator/parser dependencies, not a byte-identical checked-out repository:
- Existing V54 standalone properties: **5/5 pass**.
- Existing V54 development synthetic tests: **4/4 pass**.
- New V54 two-answer corruption counterexamples: **2/2 pass**.
- V55 offline fallback controls: **3/3 pass**.
- **626/626** counterfactual repair-input invariants across three historical seeds × two recoded codebooks, plus representative end-to-end **reconstructed parser** recovery from corrupted originals and corrupted new challenge answers for each calibration. This is an invariant check, **not** 626 expensive independent native parser runs.
- No protected evaluation seeds \`64801–64805\` evaluated; A/B are recodings, not independent replications.
- Local noise sensitivity: 250 attempts per seed/rate/method on three existing development seeds, codebook A only, for p=0%, 0.1%, 0.5%, 1%, 2%. This is not real-world noisy-oracle evidence.

The local evidence package and SHA-256 manifest are available separately; original source file hashes must be verified in a future exact checkout.

## Exact-checkout offline gate (NOT RUN)

\`\`\`bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_distinct_cycle_v54*.py' -v
PYTHONPATH=. python -m unittest discover -s tests -p 'test_adaptive_verifier_v55.py' -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_v54_distinct_cycle_dev \
  --output artifacts/v54_authentic_dev.json
\`\`\`

**Promotion requirements:** authentic native tests, all six complete rule chains correct/covered, no teacher/heldout leakage, exact query billing, an offline error-noise policy study with the *actual* implementation, and independent confirmation that previous-learning total cost improves over scratch. Keep this stack draft; do not merge into main or release protected seeds.

## Next research decision

A single-error repair policy is a bounded infrastructure component, not the original Mentra goal. Once the native-gate issue is resolved, stop sidecar iteration and prioritize V46/V47 factor accessibility, comparable fully plastic scratch baseline, actual shared-weight retention with zero old-task rehearsal, and decreasing **total** acquisition costs over at least five new skills.
