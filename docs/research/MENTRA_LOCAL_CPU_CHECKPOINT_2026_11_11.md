# Mentra local CPU development checkpoint — 2026-11-11

Status: **development research only**. This document records validated observations, not completion of the Foundation V1 objective. Work was executed locally; GitHub is only used to version changes, not to run training.

## Motivation and results

The original V46 experiment had 0/3 full six-skill chains for AGENT-pretrained models and 3/3 for scratch under its original objective. Local debugging found factor-output collapse, cross-verb-family orientation conflict, poor hidden-feature conditioning, and an ineffective restored-input penalty. The current local research explores several repairs. They are not locked V46 improvements.

The most recent eight-state successor experiment assumes a **single cyclic permutation** and repeated-transition composition. Six privileged teacher transitions identify the successor mapping; at five it refuses to guess. On the earlier three development seeds, the taught successor matched engineered modular features and reached 15/15 new-skill validation gates for pretrained and scratch. Under a stricter non-overlap split, it initially reached 27/30 gates; extending only the three failed skill runs by up to 40 steps produced 30/30 with 80 additional optimizer steps total. The extended budget was selected *after inspecting* failed development runs, so it is exploratory, not prospective confirmation.

The saved source model retained 128/128 old AGENT predictions on its separate frozen path. This is **not** shared-weight retention. Other local experiments found that the learner can reuse some prior representations, but neither the AGENT-pretrained condition nor the engineered successor method established decreasing total or marginal learning cost relative to an appropriately stabilized scratch control.

## Repository-facing validated improvement

mentra/finite_state_successor.py is a small, pure-Python, bounded constraint solver for a teacher-labelled finite successor relation. It refuses contradictory, duplicate-destination, and underdetermined data. It queries only until the evidence uniquely identifies a single cycle. It has no neural dependency, no direct hidden task labels, and no claim to infer the single-cycle prior or general modular arithmetic autonomously.

Local verification: the extracted earlier research archive ran 139/139 tests; after inserting this module and its 12 new tests, the integrated local snapshot ran **151/151 tests** using Python 3.13 and PyTorch 2.10.0+cpu. These are local snapshot results, **not** a claim that the complete PR #26 CI passed.

## Outstanding gates

- Demonstrate skill acquisition and retention across >=5 sequential skills in >=2 independent rule families without replay of old data.
- Show retention under shared plasticity, not only frozen-head/path routing.
- Show adaptation is cheaper with each additional skill against matched scratch/reuse controls, including foundation-teaching and calibration costs.
- Pre-register a protocol and replicate with untouched fresh seeds. The V46 protected fresh seeds remain sealed.
- Discriminate finite cycles from paths and branching/contradictory dynamics; measure oracle-query efficiency without assuming a cycle.

No research result above authorizes merging into the main branch. Keep this checkpoint and experiments on PR #26's research branch.
