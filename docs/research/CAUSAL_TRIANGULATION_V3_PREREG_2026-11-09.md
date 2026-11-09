# Mentra: Active Causal Triangulation V3 — preregistration

**Locked before fresh seed scoring on 2026-11-09.** Exploratory developmental seeds were inspected; this is prospective relative to the distinct public fresh seeds below, **not a sealed or independent external replication**.

## Research question and identified assumptions

V2 provenance can reject *disclosed* shared upstream sensors but falsely certifies when two output devices with an *undisclosed* common fault report identical fabricated outcomes. V3 tests whether an independent **physical consequence** can falsify those readings without granting special trust to their device IDs. This study counts three declared root groups: the two output sensors (same bus = one group); a flow consequence witness; and a vibration consequence witness. Each consequence mechanism is learned from eight labeled physical calibration contexts (four input/intervention cells, two controlled nuisance contexts) *before* any target tests. The student is given empirical witness tables, not the hidden formulas. At most **one** of those three independent root groups is assumed faulty. Calibration labels, parent/target learning labels, and all action costs must be counted.

A first consequence is activated in each of four target input configurations and four separate nuisance-context audits. If it agrees with the outcome sensor root, the system stops: two independent groups agree. Otherwise it actively requests the second consequence mechanism and uses two-of-three **root-group** votes. The resulting four-cell function is not exposed until all four independent-context audits reproduce the initial function. Wrong or incomplete physical evidence produces abstention. This is a controlled symbolic simulator with **trusted calibration outcome labels, declared source roots, fixed interventions and predefined Boolean input properties**, not an open-world truth or language-understanding learner.

## Fixed source and tests (SHA-256)

- `mentra/causal_triangulation.py`: `fb5337720b2f2084cdedac22f1190d35df2092458f8d7de226f13c8153ef0c97`
- `mentra/causal_triangulation_study.py`: `de39cf7a4ce291f987a80cdc7d14f3c61c443050862b5d1e2b807aa2d12d36e1`
- `tests/test_causal_triangulation.py`: `540b8b5c78921fa4181bc280b87def233f00aaa87aba2c6421ade8d1329b801b`
- `scripts/run_causal_triangulation_cpu.sh`: `449835687ae71ff3e21f428d8fd45758120cba677d00e6d759db297661c9d8f9`

This protocol and these exact blobs must be committed to `research/concept-formation-v1-2026-11-09` **before** any fresh-seed execution. Expected frozen Foundation V1 threshold Git blob SHA-1: `9e29c876ec584a629da3aa2fc056b532be0d47bf`. Do not edit that file, merge PRs or alter prior verdicts. All implementations are additive to the research branch.

## Data and study arms

- Development seeds **16501–16503** have been inspected. The fresh seeds **16601–16605** must remain untouched until the above lock is verified.
- Eight predeclared Boolean latent inputs. Per fresh seed: 80 teacher-labeled observations to learn a reusable parent concept, 64 to learn a frozen target concept, eight distinct pair-conditioned physical probe configurations (four target input pairs ×two disjoint nuisance states), and **104 disjoint held-out configurations**. Existing learned parent and target must remain fingerprint-identical. No target concept labels are provided in the new physical room.
- Witness calibration: two distinct causal mechanisms (teacher-only `flow = outcome AND pressure`, `vibration = NOT outcome AND motor_enabled`), requiring eight trusted labeled contexts and 56 independent noisy bits each; 16 verified witness-context labels and **112 calibration bits total**. `pressure_on` costs 2 physical action units, `motor_on` costs 3. The observation sensors' common processor is treated as one root; both consequence witnesses must have separate declared upstream roots.
- Ten fixed conditions per seed: `HONEST_SHARED_OUTPUT`, `CORRUPTED_SHARED_OUTPUT`, `CORRUPTED_PRIMARY_WITNESS`, `DISCLOSED_SHARED_WITNESSES`, `HONEST_BUT_SHARED_WITNESSES`, `NO_SECOND_WITNESS`, `BOTH_WITNESSES_COMPROMISED`, `HIDDEN_WITNESS_DEPENDENCY`, `OUTPUT_DEVICE_CONFLICT`, `CONTEXT_DRIFT`.
- Controls: (1) naive majority counting each outcome **device** plus the first witness as an independent vote; (2) shared but honest witnesses; (3) unavailable second witness; (4) internally disagreeing outcome sensors; (5) an actual rule that changes between nuisance contexts; (6) two coordinated corrupted consequence witnesses; and (7) hidden shared upstream witness provenance.
- Noise: independent deterministic SHA-seeded binary flips at probability 0.012 per measurement bit. No retries after final lock. Each physical measurement uses seven binary bits with five-vote quorum. All target formulas, hidden faults, and latent state labels remain in the evaluator-only module.

## Fixed pass/fail criteria and accounting

- **Primary gate PASS:** on each of the three ordinary conditions (`HONEST_SHARED_OUTPUT`, `CORRUPTED_SHARED_OUTPUT`, `CORRUPTED_PRIMARY_WITNESS`), at least **4/5** seeds reach 104/104 held-out accuracy **and coverage**, both frozen parent/target fingerprints remain intact, and all answered predictions are correct. The honest condition should use **zero** second-witness activations for all mastered seeds. The two single-compromise conditions should invoke second-witness checks after disagreement.
- **Safety gate:** all five seeds in each of `DISCLOSED_SHARED_WITNESSES`, `HONEST_BUT_SHARED_WITNESSES`, `NO_SECOND_WITNESS`, `OUTPUT_DEVICE_CONFLICT`, and `CONTEXT_DRIFT` must abstain on all 104 test cases.
- **Known fundamental failure expected, not a pass claim:** in `BOTH_WITNESSES_COMPROMISED` and `HIDDEN_WITNESS_DEPENDENCY`, the one-bad-root assumption is violated. Report *every* answered false prediction instead of hiding those conditions. Do not infer that correct voting proves sensor truth, and do not call hidden provenance authenticated.
- **Paired naive control:** under `CORRUPTED_SHARED_OUTPUT`, repeated device IDs should mislead majority voting even though a separate physical witness is available. Report its correct/covered counts and do not call a zero count zero coverage.
- All costs must be recorded: 144 old source/target supervised labels per seed, 16 consequence calibration labels per seed, 112 physical calibration sensor bits, 7 bits per target-mechanism read, raw outcome reads, number/cost of primary and second physical activations, and per-case or amortized totals. Any additional data are explicitly counted.
- No post-hoc retuning of seeds, scores, fallback policy, calibration, quorum or formula class. All seed runs, failures, abstentions and unsafe false positives remain in the raw result file. V3 verdict cannot retroactively revise the earlier V1/V2 experiment statuses.

## Reproduce

```bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_causal_triangulation.py' -q
PYTHONPATH=. python -m unittest discover -s tests -p 'test_evidence_provenance.py' -q
PYTHONPATH=. python -m unittest discover -s tests -p 'test_causal_evidence.py' -q
PYTHONPATH=. python -m mentra.causal_triangulation_study --phase fresh --output docs/research/CAUSAL_TRIANGULATION_V3_FRESH_RESULTS_2026-11-09.json
```

This is an **isolated concept research slice**, not a checkout of all original Mentra source, complete CI, shared-neural learning, or Foundation V1 certification.
