# Mentra semantic drift V1 — results, corrections and adjudication

**Date:** 2026-11-09. **Verdict:** BOTH PREREGISTERED SYNTHETIC FEASIBILITY GATES PASS. **Not** a broad meaning-understanding or continual-neural-learning breakthrough. The preregistration and exact original source blobs were committed to research PR #26 **before fresh seeds 10201–10205 were run**. Every fresh seed was evaluated and none failed. Python 3.13.5; no neural optimizer, no GitHub Actions, no changes to frozen Foundation V1. The two studies reuse the same seed/task structure and are correlated, not two independent confirmations.

## Study A — semantic remapping from stable physical dynamics (no new-room concept labels)

| Seed | Repaired target | Earlier source retained | No action-ID repair | Misleading timing control | Misleading alignment status |
|---|---:|---:|---:|---:|---|
| 10201 | 224/224 | 224/224 | 110/224 | 58/112 | SEMANTIC_DRIFT_DETECTED |
| 10202 | 224/224 | 224/224 | 113/224 | 58/112 | SEMANTIC_DRIFT_DETECTED |
| 10203 | 224/224 | 224/224 | 107/224 | 61/112 | SEMANTIC_DRIFT_DETECTED |
| 10204 | 224/224 | 224/224 | 116/224 | 57/112 | SEMANTIC_DRIFT_DETECTED |
| 10205 | 224/224 | 224/224 | 117/224 | 61/112 | ACTION_IDENTITIES_STABLE |

- Main: **1,120/1,120 correct + covered** across two action-identity changes ×112 held-out cases ×5 seeds; **1,120/1,120** retained source concept predictions. Five of five seeds pass both stages. No-repair **563/1,120 (50.27%)**.
- **Important failure:** independently changing physical response timing causes the mapping to look plausible but be WRONG: only **295/560 (52.68%)** target correct, even though the match is treated as supported. In seed 10205 the matcher reports `ACTION_IDENTITIES_STABLE` despite changed underlying meanings. This is a demonstrable **false sense of certainty**. The prototype does not automatically discover or recover this failure without another anchor.
- Equalized response latencies: all five reject mapping as `AMBIGUOUS`, and decoding abstains. This gate is necessary but not sufficient for safety.
- Identifiability condition: known persistent, distinct response latency per physical factor (engineered as delays 1 through 8) and stable dynamics despite action renaming. Without persistent distinguishing cues, zero-label semantic identity is not recoverable from anonymous permutations alone.

## Study B — functional consensus using trusted old-concept responses (16 *new* labels)

| Seed | Verified target | Prior source retained | No repair | Wrong timing | Supported possible mappings |
|---|---:|---:|---:|---:|---:|
| 10201 | 104/104 | 104/104 | 55/104 | 55/104 | 144 |
| 10202 | 104/104 | 104/104 | 52/104 | 49/104 | 144 |
| 10203 | 104/104 | 104/104 | 55/104 | 55/104 | 144 |
| 10204 | 104/104 | 104/104 | 48/104 | 48/104 | 144 |
| 10205 | 104/104 | 104/104 | 52/104 | 49/104 | 144 |

- Main: **520/520 correct and covered** on fully disjoint 104-case held-out test configurations ×five seeds; **520/520** earlier source predictions retained. Both preregistered feasibility thresholds pass. Wrong timing control **256/520 (49.23%)**, no semantic repair **262/520 (50.38%)**.
- Teacher answered **16 labels per new room**: 8 individually activated interventions ×2 already learned frozen concepts. These exact eight one-hot probe states are excluded from all 80 source-training cases, 64 target-training cases and 104 evaluation cases.
- For every seed, the probes leave **144 compatible action permutations**, not a unique physical identity. Instead of inventing one, the student applies **all** compatible mappings and emits an answer only if all frozen concept predictions agree. On these particular parity concepts agreement holds for every held-out case. A source-concept change is not necessary; previous learned knowledge remains frozen.
- The code rejects missing, contradictory or malformed probes. A separate AND-example test proves one-hot concept probes can be insufficient; it refuses overconfident prediction when >2048 mappings remain. When an additional frozen AND concept creates functional disagreements among plausible mappings, the learner abstains on those questions. **The method is task-portfolio-specific and may be unable to answer new concepts that distinguish currently equivalent physical actions.**

## Resource and provenance audit (full costs, not just marginal target learning)

| Component | Study A, per seed | Study B, per seed |
|---|---:|---:|
| Historical source concept labels | 80 | 80 |
| Historical target concept labels | 64 | 64 |
| New-room trusted concept probe labels | **0** | **16** |
| **Total supervised concept label presentations** | **144** | **160** |
| Before/after unlabeled intervention pairs | 1,536 (6 calibration conditions ×8×32) | 768 (3 conditions ×8×32) |
| Unlabeled temporal observation trials | 480 (5 conditions ×8×12) | 192 (2 conditions ×8×12) |
| Sensor frames for temporal trials | 21,600 (480×9×5) | 8,640 (192×9×5) |
| Test cases per evaluated new-room condition | 112 (2 stages + adversarial) | 104 |
| Stored raw training examples | 0 | 0 |

**Documented accounting correction:** The FIRST, preregistered Study A run incorrectly reports `intervention_cost.temporal_rooms_observed: 4` although the actual call paths invoke profile measurements for **five** conditions (original source; first drift; second drift; ambiguous timing control; deceptive timing control). Every originally emitted metric is retained in `SEMANTIC_DRIFT_TIMING_ORIGINAL_RESULTS_2026-11-09.json`. After observing this ledger error, **only that integer** was changed to 5 and a strict regression assertion was added. A deterministic rerun of the same five seeds produced **bit-identical predictions, detected mappings, costs other than that one field, and control outcomes**, ignoring elapsed time. The corrected receipt is separately preserved as `SEMANTIC_DRIFT_TIMING_COST_CORRECTED_REPLAY_2026-11-09.json`. This is a *post-run reporting correction*, not a pre-registered model change and not a new independent replication. The original source blob SHA-1 remains in the Git commit history.

### Original result checksums (SHA-256)

- Study A first-run raw JSON: `5dadbe3777d34f464dab6684126e5173edc67bda1432d0567f97de85c427141e`
- Study A post-run metadata-corrected replay JSON: `c0b010e7dd82f875d4bc97207309b41290a06fbb15ea7bd99d7f62b50cf5705f`
- Study B raw JSON: `4d9e7c71fa7e707b531d742abe22fc5f0a9af6d1b6650266cdeae29264309bd3`

## Scientific limits and next idea

These systems do not autonomously understand what an intervention means. **Two external kinds of ground truth are built in:** stable physical temporal response signatures (Study A) or trusted yes/no answers to stored concepts (Study B). The teacher designs eight binary intervention effects, a controllable all-off baseline, a fixed sensor redundancy and Boolean concept families. Prior source-learning costs dominate marginal reuse cost. No real-world sensory domain, language, unknown-arity causal discovery, safety-critical action handling, uncontrolled feedback trust, or continuous shared neural weight update has been tested.

**Next research question:** when stable physical signatures and affordable trusted probes are both absent, can the learner identify what *cannot* be inferred and select interventions that break semantic equivalence classes with a minimal number of trustworthy observations? A correct abstention is preferable to a confident but unidentifiable claim.
