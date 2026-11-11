# Mentra V54 — Distinct cross-link verification (development only)

**Status:** draft, unmerged. This is a topological detection/refusal candidate, not a neural lifelong-learning or real-world noisy-oracle breakthrough. GitHub Actions is out of credit, so repository-native checkout tests remain pending.

## Problem and change

V53 spends some extra verifier queries repeating the exact same original observation-pair equality question. If an oracle repeats an identical wrong answer, the graph may silently accept it. V54 exchanges two within-component challenge queries from different original graph components for two different cross-component questions. This preserves the number of paid queries and the cycle checks without reading the answer bit. Some topologies cannot eliminate all repeats at fixed cost; there is no universal zero-repeat guarantee.

## Local evidence (RECONSTRUCTED source formulas, not byte-identical native checkout)

- 5 standalone property tests passed, covering 100 deterministic random forests and 60 random multigraphs. An initial overbroad multigraph assertion was corrected: zero repeats are not universally possible.
- 4 separate reconstructed development tests passed.
- Historical development seeds 64701–64703 and two token-ID recodings A/B per seed; these are not six independent seeds.
- 384 initial verifier answers +242 newly requested =626 total for both V53 and V54. V52 reported 1,128 in its different majority-repair design.
- V53 repeated 132 original-question signatures; V54 repeated 0 on these six development calibrations by swapping 72 query pairs.
- Clean signed graphs were consistent. All 384/384 individual original-bit flips and all 242/242 individual added-bit flips were detected/refused.
- V53 silently accepted 132 counterfactual identical-question group corruption scenarios in this reconstructed graph test. V54 has no original/new identical-query duplicates in this cohort. It remains vulnerable to other coordinated or correlated errors.
- The reconstructed V51 parser preserved bit-identical heldout factor predictions (128/128 per channel up to global sign); largest parity components can change.
- The offline V54 fail-closed entrypoint was additionally tested using a reconstructed parser shim for six calibrations and 626 single-bit counterfactuals. Original native modules, full task_laws, and original Transformer weights were NOT run.

## Native offline checkout gate — NOT RUN

Run on an exact authenticated repository checkout with Python and PyTorch; GitHub Actions is not required:

    PYTHONPATH=. python -m unittest discover -s tests -p 'test_distinct_cycle_v54_standalone.py' -v
    PYTHONPATH=. python -m unittest discover -s tests -p 'test_distinct_cycle_v54.py' -v
    OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_v54_distinct_cycle_dev --output artifacts/v54_authentic_dev.json

Promotion requires all six full task chains reach 3840/3840 correct and covered, 626 paid verifier answers, all 384 original and 242 new individual corruptions refused, zero original-query repeats in these six calibrations, and heldout factor predictions preserved.

Protected seeds 64801–64805 remain locked. Do not merge, revise historical evidence, or claim a breakthrough.

## Scientific limitation

The grammar is researcher-engineered, action identities supplied, downstream GF(2) learner supplied, oracle deterministic. V54 is detection/refusal not repair, and does not demonstrate positive pretraining transfer, shared-plasticity retention, or declining total learning resources. Following authentic offline replay, return research to V46/V47 factor accessibility and shared-weight learning controls.
