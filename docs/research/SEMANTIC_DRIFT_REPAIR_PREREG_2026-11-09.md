# Mentra Semantic Drift V1: two independent repair mechanisms

**Date:** 2026-11-09. **Status:** PROSPECTIVE experimental protocol; commit protocol and unchanged source bytes **before** scoring fresh seeds 10201–10205. Additive to `research/concept-formation-v1-2026-11-09`, never modify Foundation V1 thresholds/checkpoints. Owner explicitly delegated further CPU research. No GitHub Actions, optimizer, neural model training, or Foundation gate change.

## Hypothesis and identifiability

Last Stage A grounding assumed that action identifier `i` retains the same physical meaning across sensor rewiring. In the new simulation the site changes the meaning of the action IDs **twice**, while its sensor layout and polarities are also independently changed. The correct action-ID mapping is **not supplied to the student**. A source concept (three-factor parity, 80 source teacher labels) and a target concept (XOR of that source with a fourth factor, 64 target teacher labels) are learned in two other environments, frozen, and then reused in the new environment. As before, 26 noisy sensors, 8 latent binary factors, 3 channels per factor, 8% bit noise and five frames for object decoding. All feature and task labels are held by the study driver, never imported by learner modules.

**Two distinctly scoped studies, same five fresh seeds 10201–10205.** These are public synthetic seeds, not a cryptographically sealed terminal. Development-only 10111–10113 were inspected, and the study/protocol designed using their results. The two studies share task families and source costs and MUST NOT be called independent scientific confirmations of each other.

### A. Zero-new-task-label response-timing identity recovery

`mentra/intervention_drift.py` learns a **temporal change signature** for each physical action from 12 unlabeled probe trials per action and 9 phases per trial, with five noisy sensor frames per phase; calibrate each site with 32 unlabeled before/after transitions per action. A response gradually turns on at one of eight **stable, distinct physical latencies**. Student never knows the latent factor, true permutation, or teacher target law. It compares the eight causal fingerprints from the original room to each new room, validates the match cost, margin and bijection, and reorders observed properties into canonical conceptual coordinates. If signatures collapse or conflict it **invalidates prior mappings and abstains**, rather than reusing stale alignments. The second action-ID remapping occurs without changing stored source/target concepts.

- Input universe: 256 configurations, disjoint SHA-ranked 80 source / 64 target / 112 new-room held-out per seed. No new-room task labels; 112 test cases scored in **each** of two remapping stages (total 224 per seed).
- Controls: raw observed-ID decoding with **no** semantic repair at both stages; all physical response latencies equal (should abstain); **adversarial independent response-latency change** (should expose a *confident wrong matching* and must be reported as failure, not suppressed).
- Prespecified feasibility gate: at least **4/5 seeds** obtain 112/112 target and 112/112 retained source concept predictions at **both** stages with no new-room teacher labels; no-remap control below 112/112 on all five seeds; all equal-response controls refuse mapping. Report actual adversarial failures separately. Even a PASS proves only recovery of identity from a **unique stable temporal fingerprint** (an engineered environmental cue), NOT recovery of arbitrary action semantics.

### B. Trusted-concept probes when physical timing itself changes

`mentra/semantic_anchor_repair.py` uses a second, **supervised** repair mode, not misleading timing. A teacher answers two known learned concepts on the effects of each of eight isolated actions from an all-off baseline (**16 new-room concept labels**). These eight one-hot probe states are reserved and excluded from source, target and held-out tests. The remaining 248 configurations are separately SHA-split: 80 source / 64 target / **104 held-out**. Learner receives only the eight observed-action IDs and pairs of yes/no answers; never the underlying canonical factor IDs, the true target law, or the full examples. It searches **all compatible bijective action remappings** up to a hard cap (2048), and predicts only when every compatible mapping gives the same frozen-concept outcome. A result may be supported for the existing portfolio even though individual physical identities remain unknown.

- Main room has a shifted action-ID mapping **and** latencies independently shifted relative to physical semantics (timing-only repair is actively deceptive). Source/target learned concepts are frozen; no new-room target training beyond the **16 trusted isolated-effect probe labels**. Evaluation on 104 disjoint held-out configurations/seed.
- Controls: unaligned observed-ID decoding; temporal-only confident but wrongly mapped decoding; **missing probe**, contradictory probe, and an AND-like concept whose isolated effects are insufficient to identify a multi-feature relationship (must reject or abstain).
- Prespecified feasibility gate: at least **4/5 seeds** show 104/104 covered and correct target **and** source-retention predictions, using 16 new-room labels, and no source mutation; timing-only and no-repair baselines both below full mastery on at least 4 seeds. Missing and contradictory probes fail closed. Report the **number of compatible permutations** and ambiguous output cases, not an invented unique physical identity.
- Full supervised cost **per seed**: 80 old-source +64 old-target +16 new-room probe labels = **160 supervised labels** (plus unlabeled intervention/sensor evidence and evaluation); not 16 total. The zero-label study uses 144 labels learned in old rooms. This is **not** label-free autonomous self-correction.

## Boundaries, mismatch risks and non-claims

1. A **symmetric world with no stable observable fingerprints and no trusted semantic anchors is unidentifiable**: the student cannot infer old feature names from a bare permutation of anonymous actions/sensors. Correct behavior is to abstain or request external evidence.
2. Stable timing can be a **false proxy** if the physical latency changes independently of function. The no-label stage MUST report this failure. The probe verifier is concept-portfolio-specific, not a universal proof of the action's identity; all compatible mappings must agree to answer.
3. Isolated probes require a controllable all-off baseline, known action IDs, accurate trusted binary labels, and concepts well-represented by the frozen rules. If an AND concept has no informative singleton responses, the verifier should refuse. No new sensory modality, autonomous choice of interventions, natural language semantics, or continual neural weight training is demonstrated.
4. Previous public synthetic results already informed these designs. Fresh seeds are preregistered **within this iteration**, not externally sealed. No alpha-adjusted statistical generalization claims with n=5; no Foundation V1 breakthrough verdict.

## Fixed source bytes (SHA-256; before touching fresh seeds)

| File | SHA-256 |
|---|---|
| `mentra/intervention_drift.py` | `cbdcae535951c8fa8ae3674b8115f8f0d31625e201010c811d4b3555e6cd47f0` |
| `mentra/intervention_drift_study.py` | `086833a688d55d774872d10bbdc95a8a72e7882635fabe22658e8c9ebb746801` |
| `mentra/semantic_anchor_repair.py` | `8d96d0929455d9646e3ca2fec9a1d1acb0fd8f70e4b227e30f8a00435af8e255` |
| `mentra/semantic_anchor_study.py` | `637aed0624c008a798344c42400bbc358147c83a1c3d46b0dc60b033603f0889` |
| `tests/test_intervention_drift.py` | `e88ee1230ce5123a446e66e5fc1621f069c992c015c138c1e512eb2125f678cf` |
| `tests/test_semantic_anchor_repair.py` | `22d62140ea1ec2b5dc619fa61e743591ad12d644e19ffaccb1b961f3ae64feec` |

Before preregistration, **24 scoped local tests passed**: 11 prior grounding, 6 temporal drift, 7 functional anchor. Full original-repo CI is not claimed. On fresh seed failure, preserve the failure row and original source; do not silently retune thresholds or choose different seeds.
