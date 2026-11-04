# Mentra V0.14 — Strict-retention structural-transfer pilot

**Status: STOPPED AT PREREGISTERED PILOT GATE; research only. No trained checkpoint selected, no promotion, and no independent final test read.** Stable official checkpoint: **V0.3**.

## Question

V0.13 established that the old rehearsal schedule skipped entire roles, and that equal-frequency rehearsal could still conceal major regressions. Before further scaling, this experiment asks whether transferring half of the prior-order rehearsal capacity to the particularly fragile **first-actor** role improves stability relative to evenly balanced rehearsal, while maintaining new-task learning.

The comparison is deliberately narrow: it does **not** compare transformer architectures, GPU training, or a teacher LLM. It evaluates one old-skill replay-allocation decision on the original 254,592-parameter CPU student.

## Frozen prospective protocol

`BENCHMARK_V0.14_PROTOCOL.json` was generated and committed on branch `research/v0.14-role-retention-transfer` in commit **`ab2524037337a14901f2a09e6b096e242d2f8a9e`**, **before training or final inference**. Canonical protocol SHA-256: **`1198b7bdc6191d3324144ceb7ce65af6ec8fb56aa5006abf824e727701d9aea1`**.

- The pilot used seed **1410**, starting with the unchanged V0.10 seed-1012 contrastive research weights, SHA-256 **`fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`**.
- Four questions per sentence: first actor, last actor, first action, last action. Both event orders are included. Whole-sentence success requires all four exact answers.
- New five-letter synthetic words (same nine-letter alphabet), with globally disjoint training, validation and final-test words across pilot and two reserved corrected seeds. V0.12/V0.13 five-letter words were explicitly excluded. Five-letter length differs from V0.10: this is not a cross-version causal control.
- Six new training sentence structures; three completely different validation families; three additional, separately frozen final families. All individual prompt/answer sequences fit the model's 64-byte context. Exact templates were checked against known V0.9–V0.12 and V0.11b formats.
- Both rehearsal policies had the same source weights, 40 pilot optimizer updates, batch size 16, learning rate 0.00012, training pairs, new-task samples, previous training-only corpora, and number of replay steps per category. Only the old **order-skill selection at existing rehearsal steps** changed.
- Balanced policy allocates all four previous order roles equally across complete cycles. `first_actor_tilt` reserves the first prior-order replay slot of every 20-step cycle for `first_who` and rotates the other slot across the remaining three roles. At 240 updates this would allocate **12/4/4/4** prior-order rehearsal slots instead of **6/6/6/6**.
- Checkpoint-selection guard combines the historical old QA/copy/language/aggregate retention checks with **independent per-role** bounds: QA <=10 percentage points loss, grammar <=20, and each previous order role <=15. Candidate selection ranks lowest-family whole-sentence accuracy, then overall whole-sentence accuracy, then weakest question role. Source weights remain the fallback.
- The protocol reserved two further source-seeded training runs of 240 updates each (1412, 1413), but the pilot was the go/no-go check. The expensive stage was **not** attempted after both treatments failed the pilot gate.

## Observed pilot result (40 updates per arm)

| Diagnostic, seed 1410 | Balanced | First-actor tilt |
|---|---:|---:|
| Fully correct *new validation sentences* | **0/72** | **0/72** |
| Last-actor question accuracy on new validation | 7/72 | 7/72 |
| Original QA `who` / `action` | 100% / 100% | 100% / 100% |
| Previous grammar `action`, source | 30/32 (93.75%) | 30/32 (93.75%) |
| Previous grammar `action`, after pilot | **23/32 (71.88%)** | **21/32 (65.62%)** |
| Previous grammar `action` regression | **21.88 points** | **28.12 points** |
| Passes strict per-role gate? | **No** | **No** |
| Selected update | **0 (source model)** | **0 (source model)** |

The prior grammar `action` regression exceeded its **20-point** threshold in both arms. The older QA and copying tasks were retained in this pilot; neither treatment produced a whole-sentence validation gain. The first-actor-tilted arm was **not** better on the primary metric in this short pilot.

Full unsummarized source, final-step and per-role observations are checked into [`benchmarks/v0.14_pilot.json`](benchmarks/v0.14_pilot.json). Measured combined pilot runtime: **10.224 seconds** on CPU, excluding test-suite execution. The original source checkpoint SHA-256 was checked unchanged after running.

## Decision and inference limits

**Stop the V0.14 experiment at the pilot gate.** The 240-step paired replication was not launched. No new V0.14 `.pt` checkpoint was saved; the final-test families were **not evaluated**. The small pilot may be too short to assess the long-run value of extra first-actor rehearsal, so it does **not** establish that the targeted policy is inferior over 240 updates.

The result establishes something narrower: **concentrating first-actor rehearsal did not prevent early grammar-action forgetting under the frozen V0.14 setup**. Simply reassigning old-order rehearsal slots is not sufficient evidence of stable sequential learning. Previously observed checkpoint successes remain research-only and were not reinterpreted or promoted.

**Next proposed experiment:** diagnose optimization interference between new-task learning and fragile *grammar-action* retention using small, paired, training-only gradient probes and batch-level loss checks, without consuming another independent structural final-test split. After finding a defensible mechanism, freeze a new benchmark and resume bounded CPU comparisons with the strict per-role gate. Do not make model size/GPU purchases based on this pilot.

## Reproduction and safeguards

```bash
python -m pytest -q tests/test_retention_transfer_v014.py
python -m mentra.retention_transfer_v014 --freeze --protocol /tmp/mentra-v014-freeze.json
python -m mentra.retention_transfer_v014 \
    --pilot --seed 1410 --protocol BENCHMARK_V0.14_PROTOCOL.json \
    --report reports/retention_transfer_v0.14-reproduction.json
```

The CLI refuses to overwrite the original report. The default `legacy` policy in V0.12 remains unchanged for historical reproduction; V0.14 explicitly opts into the new policies and strict selection gate. Neither training policy reads the final test during the pilot. All research data referenced in GitHub consists of code, protocol, tests and small reports; historical V0.10 and V0.12 weight backups remain in ChatGPT Library and are required to resume the exact source state.
