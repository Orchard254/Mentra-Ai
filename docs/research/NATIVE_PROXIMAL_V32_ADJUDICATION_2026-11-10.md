# Mentra V32 — proximal shared-neural retention, fresh-seed adjudication

**2026-11-10. Verdict: PRIMARY_PROXIMAL_ADVANTAGE_FAIL; SECONDARY_DIVERSE_ADVANTAGE_FAIL; STRICT_RETENTION_FAIL; SAME_CAPACITY_NO_REPLAY_AND_CPU_CONTROLS_PASS.** The idea did not replicate. This is five synthetic, manually defined Boolean skills with explicit routing and frozen original native Transformer; a smaller shared neural torso is updated across skills. It is not general language learning.

## Locked integrity and execution deviation

- V32 preregistration was committed **before** looking at reserved source seeds as commit `b86c8b69956aeedc1970e57a875589831f060e4e`, with prospectively fixed parameter choices, gates, seed list and code/test SHA-1 Git hashes. All **6/6** original code blobs and the protocol SHA were read back and verified against the remote draft PR #26 before attempting fresh scoring. No training-method, seed, hyperparameter or task-label changes after preregistration.
- **60/60** scoped tests passed again after the remote lock, including exact original V30 first8 per-stage score parity on an older development identity seed. **The original full GitHub repository CI has NOT been run**. The original native `MentraLM` and bridge source bytes were verified, but full checkout test coverage is not claimed.
- **Execution deviation:** the first all-seed invocation was interrupted by an environment execution limit **without producing a results JSON**. Since it could have partially trained some seed models before interruption, the five preregistered seeds were executed as separate processes under the **unchanged locked methods** and their complete records combined. These runs **are not extra independent replications**. The protocol's strict “exactly once” execution order was therefore not met; designate **COMPLETED_WITH_INFRA_DEVIATION**, not an unqualified confirmatory pass. No results were examined or code tuned from the interrupted run.
- Five registered native training seeds exactly **55301–55305**, not substituted; **5/5** frozen native sources scored **64/64** over the 64-state finite world. Every method shared its seed's same native source and same task-specific 40 current labeled training /8 validation /16 heldout states. No task split was selected using teacher labels. Old task label rows were not replayed during any new task optimizer steps. Every earlier readout weight fingerprint remained byte-identical and the 1,024-parameter shared torso moved on each later skill.

## Actual fresh heldout results

Each method has five independent native seeds × five sequential routed skills × 16 never-trained heldout states = **400 possible final answers**, NOT 400 independent training replications.

| Method | Acquisition correct/400 | Final correct/400 | Net answers forgotten | Paired final score by seed |
|---|---:|---:|---:|---|
| **Original EWC first8 baseline** | **395** | **390** | **5** | 80,80,74,79,77 |
| Proximal correction scale 0.25 | 399 | 378 | 21 | 76,77,72,78,75 |
| Proximal correction scale 1.0 | 399 | **390** | 9 | 79,79,78,77,77 |
| **Proximal correction scale 4.0** | 392 | **386** | **6** | 77,80,77,77,75 |
| Proximal correction scale 1.0 + diverse8 | 394 | **382** | 12 | 77,78,73,76,78 |

The V32 *development* seeds 55201–55205 had suggested that the primary strong proximal option might gain +9 final answers (369 vs360), but the fresh-seed comparison changed sign: **386 vs390**, −4. The primary method only beats the baseline on **1/5** paired independent native seeds. The secondary diverse-prox method is **−8** final answers versus baseline, also only wins 1/5. The weaker proximal scales either lose more knowledge or merely tie final accuracy, despite larger immediate acquisition totals; the unmastered/new-vs-old tradeoff remains unresolved.

## Prospectively fixed gates

1. **Neural and no-replay prerequisite PASS:** 5/5 native sources 64/64, old readout fingerprint integrity, equal target-label usage and no old target examples replayed in later optimizers.
2. **Primary strong proximal superiority FAIL:** final 386>=370 target, but **−4 vs baseline fails +6**, net forgotten 6 exceeds baseline5, and paired wins 1/5 less than required3/5.
3. **Secondary diverse-prox superiority FAIL:** final 382>=370, but −8 vs baseline, forgotten12 exceeds baseline5 and paired wins1/5.
4. **Primary strict retention FAIL:** primary acquisition **392/400** clears >=370, net lost **6** clears <=8, but only **22/25** per-seed-per-skill acquisition-to-final cells lost <=1 (requires >=23); worst individual cell lost 3. Total net forgetting can conceal dangerous per-skill drops; no zero-forgetting claim is justified.
5. **Weight/memory/learning dynamics PASS:** all arms had exactly **1,354** trainable shared torso plus five readout weights and two 1,024-float32 consolidation arrays = **2,048** protection float values, separate common frozen native Transformer. All old readouts frozen by checksum, shared torso updated on later skills.
6. **Matched supervision PASS:** same five skills, 220 steps ×16 current-task labels each, same LR and partitions; 1,100 steps/17,600 current-task label presentations **per seed per arm**. No old-task labeled example rehearsal. Across five source models and five arms: **400 native source training steps /12,800 source label presentations; 27,500 target optimizer steps /440,000 target presentations; 27,900 combined optimizer steps /452,800 known supervised label presentations**, excluding extra holdout/validation checks. Common source trained once per seed, not five times.
7. **Process CPU gate PASS:** primary measured training+importance CPU **5.132s** versus original EWC **5.514s** (ratio **0.9307x**) on the same local runtime; secondary **0.9681x**, both below 1.30x bound. This is not a controlled external hardware benchmark, and the proximal variant introduces additional per-step operations.
8. **No decreasing marginal training cost or general intelligence:** steps per task fixed at 220, readouts are explicitly routed and task-specific, native Transformer frozen, raw features expose the six bits, old and new tasks are hand-authored functions. The test does not establish automatic task discovery, language understanding, perpetual no-forgetting, or learning new primitive relationships.

## Scientific conclusion

**V32 is a useful falsification:** a better development score from a more mathematically separated memory correction mechanism did not reliably survive new seeds. Earlier V28/V30 shared-neural consolidation remains the preferred benchmark. Different seeds can result in near-perfect baseline retention (390/400, lost5), making it harder to show a meaningful incremental gain.

Future work should stop selecting schemes primarily by this tiny finite task world; investigate new non-Boolean tasks, task-sequence diversity, harder nonstationary features, and genuinely trainable native Transformer representation while preserving a matched negative-control baseline. External task IDs and readout-per-skill growth are major capacity assumptions.

**Evidence:** Combined complete per-seed/per-arm raw UTF-8 `V32_FRESH_RAW_COMBINED.json` (148,470 bytes), SHA-256 `c3caee72cc3bfbf8c2dd9cef9d645536c683e0c89b6b9e9a4621bbfc857088ba`; includes separate-seed run metadata, per-stage scores, CPU, frozen-weight and memory audits, and an explicit aborted-invocation deviation. Source/test Git hashes locked before scoring. Full raw JSON distributed in the conversation ZIP rather than falsely claimed to be committed in GitHub; repository has this adjudication and a browseable derived summary. Preserve all Foundation thresholds, previous V0.45 negative transfer and V28–V31 verdicts. PR #26 stays draft/unmerged.
