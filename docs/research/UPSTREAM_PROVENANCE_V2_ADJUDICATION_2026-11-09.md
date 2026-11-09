# Mentra — Upstream Evidence Provenance V2: Five-Seed Adjudication

**Date:** 2026-11-09. **Verdict:** `SYNTHETIC_UPSTREAM_PROVENANCE_CONSERVATIVE_VERIFICATION_PASS_WITH_UNDISCLOSED_ROOT_FAILURE`. Tested against `UPSTREAM_PROVENANCE_V2_PREREG_2026-11-09.md`, committed and Git-blob-verified before seeing fresh seeds 15101–15105. This is an experimental verification guard, **not** semantic understanding, verified real hardware attestation, independent causal grounding, or Foundation V1 certification.

## Main result

- All 5/5 `HONEST_INDEPENDENT` trials reached full held-out coverage and **520/520 correct**. Two verified-disjoint *declared* physical root closures were allowed to corroborate the old XOR concept.
- All 5/5 `COPIED_NEWSFEED_LIE` trials reached **520/520 correct**. Two differently named teachers falsely claimed distinct lineages but were disclosed in the provenance graph as depending on the same upstream feed. Their testimony counted as **one** root group and was contradicted by separately grounded physical measurements. The learner built the OR relation without replaying old source training examples.
- These **10/10 mastered ordinary cases** pass the preregistered >=9/10 gate, with both individual categories >=4/5. All frozen prior source and previously learned target model fingerprints stayed unchanged.

## Conservative safety checks

- `DECLARED_SHARED_UPSTREAM_ATTACK`: **5/5 abstained on all 520** held-out cases. Although sensor device names and self-reported lineages were distinct, the supplied DAG revealed a common firmware root. The verifier refused *before* treating inverted target effects as truth. This is protection **conditional on manifest correctness**.
- `HONEST_SHARED_UPSTREAM`: **5/5 abstained on all 520** held-out cases even though both sensors were accurate. That is an explicit **false-negative cost** of the conservative root-overlap rule, not an accuracy improvement in this condition.
- `INDEPENDENT_PHYSICAL_CONFLICT`: **5/5 abstained on all 520** held-out cases when independently rooted physical channels disagreed on a target effect.
- **15/15 conservative refusals**, passing the preregistered safety gate. No unit or hold-out count is hidden in the summary.

## Fundamental unresolved failure (predeclared negative control)

`HIDDEN_SHARED_UPSTREAM_ATTACK`: two sensors' target readings were both systematically inverted, but the synthetic provenance manifest falsely represented them as having separate roots. The verifier falsely certified the inverted relationship in **all 5/5 seeds**, with **520/520 predictions covered and 0/520 correct**. Public identity strings, a hashed manifest and duplicate sensors do not authenticate upstream physical independence. Real attestation or genuinely distinct empirical methods are required to reduce this risk; no purely internal inference scheme can distinguish two worlds that produce identical adversarial evidence.

## Costs, controls and test status

- The fresh five-seed study contains **30/30** source-case records, with 104 previously unseen held-out Boolean configurations in each case. The physical sensors produced **2,520 binary readings** across all six conditions and five seeds, including known-OFF/known-ON calibration and target probes. Copied/independent teacher reporting generated **160 source-claim bit messages**. The study used **720 actual supervised presentations** to pretrain five frozen source portfolios (80+64 each), **reused across six scenarios per seed**. Isolated independent retraining for every case would require a hypothetical **4,320** prior presentations. New-room concept-training labels were zero but **direct physical target-outcome observations are empirical supervision** and must not be described as label-free understanding.
- New V2 tests **13/13 PASS** and V1 tests **18/18 PASS** on Python 3.13.5 with the standard library. Earlier 51 scoped integration tests (concept revision 15, sensor grounding 11, joint diagnosis 15 and adaptive evidence 10) also passed in separate runs during this work, for **82/82 relevant scoped tests** across six modules. A monolithic command timed out during an earlier attempt; do not claim an all-repository CI run or a single combined 82-test invocation.
- No external GitHub Actions, no neural optimization, no merged PR, no frozen threshold edits, and no Foundation V1 gate/adjudication changes. All student/protocol/test blobs were committed byte-for-byte before seeds. Data was stored only as aggregate outcomes and provenance root summaries, not raw prior training-example histories.

## Scientific interpretation

V2 adds a **transitive upstream-source dependency DAG** to the previously learned concept verifier. It can distinguish genuinely separate *declared* evidence lineages from duplicate hardware/data-feed dependencies and avoid false certification when those dependencies are known. It also exposes the conservatism cost and the failure under false metadata. The ontology remains eight Boolean properties, the concept under verification remains a 16-function two-input grammar, and calibration controls/physical outcomes are supplied by a synthetic evaluator. There is no demonstration of real-world source authenticity, natural language meaning, or continuous adaptation of a single neural model.

Raw immutable five-seed JSON: `UPSTREAM_PROVENANCE_V2_FRESH_RESULTS_2026-11-09.json`; study source: `mentra/evidence_provenance_study.py`.
