# Foundation V1 — 23 static source-inspection checks (2026-11-06)

**Scope:** An explicit, independently reconstructed 23-point inventory of the source/JSON commitments, **not** a recovered verbatim transcript of the previous `23/23` inspection. Static presence is not evidence that Python, actionlint, GitHub Actions, a model, or an optimizer actually executed.

| # | Inspected invariant | Static interpretation |
|---:|---|---|
| 1 | Base protocol version and owner STOP gate | `FOUNDATION_V1`; baseline requires separate owner approval |
| 2 | Fixed model signature | vocab 256, context 64, 2 layers, 4 heads, d_model 96, 254592 parameters |
| 3 | CPU-only setting | CPU is configured; resource details require future real run |
| 4 | Exactly ten named skills | `S01` to `S10`, unique ordered IDs |
| 5 | Unique cue bytes | digit 0…9 and header `~`; cue-supported is weaker evidence |
| 6 | Two rule families in fixed S01–S05 chain | periodic and modular recurrence both present |
| 7 | Extension distinct from primary | S06–S10 cannot rescue primary five |
| 8 | Periodic laws defined | periods 2,3,4,5,6, each with distinct start symbols |
| 9 | Recurrence laws defined | sum, difference, weighted_ab, weighted_ba, affine, modulo 12 |
| 10 | Initial seeds distinct | unordered keys deterministically enumerated; recurrence pairs cannot repeat a symbol |
| 11 | Deterministic split hash | SHA-256 ranking by skill ID and unordered seed key |
| 12 | Train/heldout split | ceiling of 25% held out, disjoint unordered start-key sets |
| 13 | Selection versus sealed split | fixed separate slices of heldout starts |
| 14 | Two distinct evaluated orderings | deterministic SHA-256-sorted permutations per unordered seed |
| 15 | Encoding format | `~` + skill cue + payload, targets next byte, not header |
| 16 | Scored-mask discipline | no cue/header targets and no scored targets before min_prefix |
| 17 | Context bound | encoded input <=64 and offset + length <=64 |
| 18 | Long-length T2 | every payload total length 48–63 in evaluation generator |
| 19 | Absolute offset treatment | model combines token and position embeddings; random train/0-max test offsets |
| 20 | Numeric mastery rules | unrestricted T1/T2 >=95%; each length >=90%; separate from a1 understanding certification |
| 21 | Acquisition and censoring | 250-example grid, 11 uninterrupted passes, cap 60k; acquisition missing -> right-censored |
| 22 | Retention negative-control logic | all prior T1/T2 >=95%, each length >=90%, drop <=.02; returns `FORGETTING_DETECTED` and a1 raises on failure |
| 23 | Resource/safety reporting | marginal and cumulative including pretraining; censored ratios not imputed; weights-save flag false; authorization checked before model creation |

**Limits:** These 23 inspections do not prove 23 executed assertions in a CI trace, no optimizer steps, zero old-data rehearsal, no exact sequence overlap across future actual streams, correct anti-shortcut generalization, actionlint validity, check-run annotations, runner availability, or publication/fetch-back SHA verification. A1 adds new validation interfaces and eight new self-test methods, but they have not been executed on a byte-identical checkout by GitHub Actions.

**Changes under a1:** Slots touched, wall/CPU time, parameter-update events are report-only. Only examples and actual optimizer steps are gated; independent understanding strata and old-data count zero are additional scientific gates. For actual proof, rerun on a full repository checkout with a verified `git rev-parse HEAD` and captured stdout/stderr.
