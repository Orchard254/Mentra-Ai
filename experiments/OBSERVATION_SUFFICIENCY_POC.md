# Experiment #88 — Observation-based knowledge sufficiency

**Status:** isolated exploratory CPU experiment; not official F1→F2, a proven catastrophic-forgetting solution, or an autonomous learning agent. No N2.1 checkpoint, sealed examination, or accepted F1 weights accessed.

## Research question

Can a learner (a) explain previously unseen observations using an already learned JOIN operation; (b) defer a single anomalous observation; (c) acquire a different two-slot operation from raw input/output examples while preserving old weights; and (d) reject incoherent output examples even when the candidate memorizes training examples?

**Compared with PR #87**, the candidate does **not** receive REUSE/PENDING/LEARN labels or supplied evidence-summary features. Inputs are only pairs of the form (input sequence, observed output sequence). **The sufficiency decision policy is still HAND-CODED**, including validation thresholds. This does not prove Mentra learned autonomously when to learn.

## Frozen protocol

- 10 symbols: ABCDMNOPRW. Supervised symbol identity training: 200 optimizer steps. Record SHA-256 and freeze.
- Two-slot neural JOIN training: 500 steps on 70 of 100 ordered pairs; 30 unseen held out, including MA, CO, OW, BR, RO, WN, NC and AM. Freeze JOIN parameters.
- Reuse case: evaluate JOIN against 30 previously unseen pairs. Observed outputs equal the input pairs.
- Single contradiction: just one swapped pair, with no independent corroboration. It must stay PENDING; do not train.
- Coherent unfamiliar stream: 40 training, 15 validation and 15 final-test pairs, disjoint. Outputs are reversed versions of inputs. The evaluator is never told the word 'reverse'.
- Incoherent unfamiliar stream: same splits, but outcomes are independent random pairs, intentionally different from the existing JOIN and reversal outputs. Negative control.
- Policy checks whether JOIN explains all supplied training observations. If not, it may try a new learned two-slot head with the original foundation frozen, **only if there are >=20 training observations and >=15 validation examples**.
- Candidate is trained for exactly 450 steps; promotion within this sandbox needs **at least 95% on both training and validation**. The final-test partition is used only for reporting, not deciding acceptance.
- No recursive exploration, autonomous simulation, network calls, arbitrary growth or checkpoint promotions.

## Five-seed independent local CPU execution

Command: python -m pytest -q tests/experimental/test_observation_sufficiency_poc.py

An initial assertion expecting all five new-operator candidates to pass **failed** for seed 20261114. The training method and 95% threshold were **not changed**. We updated the tests to *preserve and expect* this conservative PENDING decision.

| Seed | Known JOIN unseen | Single anomaly | New operator train / validation / final test | Decision | Random mapping |
| --- | --- | --- | --- | --- | --- |
| 20261113 | 30/30 | PENDING | 40/40; 15/15; 15/15 | VALIDATED_NEW_OPERATOR | PENDING |
| 20261114 | 30/30 | PENDING | 40/40; **14/15**; 15/15 | **PENDING** | PENDING |
| 20261115 | 30/30 | PENDING | 40/40; 15/15; 15/15 | VALIDATED_NEW_OPERATOR | PENDING |
| 20261116 | 30/30 | PENDING | 40/40; 15/15; 15/15 | VALIDATED_NEW_OPERATOR | PENDING |
| 20261117 | 30/30 | PENDING | 40/40; 15/15; 15/15 | VALIDATED_NEW_OPERATOR | PENDING |

**Local focused tests:** 6 passed. Original foundation and JOIN parameter SHA-256 digests remained identical in all five runs. The noisy learner could often fit its training observations but failed the validation gate, so 0/5 noisy candidates passed. No official Mentra tests or GitHub Actions were independently run.

## Limits of what this demonstrates

1. The investigator generates raw input/output observations and their true outcomes. The model is still taught using supervised answer feedback, although **not** supplied sufficiency-action labels.
2. The controller deciding to REUSE, defer or train is still a **hand-coded algorithm**. Automatic discovery of when to learn remains unsolved.
3. The candidate learns only an existing two-symbol reverse-like mapping, with two fixed output positions; it has not learned recursive composition, syntax, semantics or a general new operation.
4. Synthetic task families were known to the experiment designer; the final partition is withheld by code, but this is not a sealed third-party exam. The first multi-seed failure was observed before finalizing the tests.
5. Old parameter retention is guaranteed by freezing, not by a learned preservation mechanism. Catastrophic forgetting on the real accepted F1→F2 transition remains unsolved.
6. This branch is based on draft PR #86, separate from the frozen N2.1 PR #85 and the synthetic-label gate PR #87. Do not merge, authorize official training or promote a checkpoint on these findings.

## Run

    python experiments/observation_sufficiency_poc.py
    python -m pytest -q tests/experimental/test_observation_sufficiency_poc.py

The runnable program reports SHA-256 digests of the exact observation partitions. The JSON results summary records the five seeds and the failure, not just successful trials.

## Next scientific gate

Give the system novel, externally audited observations whose operation and evidence quality are *not* selected for the learner. Compare a hand-coded controller, a learned controller and no-controller baseline on the same held-out task, with capped costs, old-task retention and false-promotion thresholds. Only then test interaction with genuine Mentra F1 and F2 under a separate registered protocol.
