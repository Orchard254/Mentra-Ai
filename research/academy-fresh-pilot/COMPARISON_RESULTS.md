# Matched Academy teaching comparison — operation not yet learned

Executed 2026-11-16 using `scripts/compare_academy_mappings.py`, implementation
commit `68541b2`. See [the registered protocol](COMPARISON_PROTOCOL.md).
Both planned arms completed. **Exploratory learning criteria failed.**

## Observations

| Measure | Shared parent | Fixed repetition | Balanced contrastive |
| --- | ---: | ---: | ---: |
| Original TRAIN examples | 30/30 | 30/30 | 30/30 |
| Both-key fixed practice | not scored | 60/60 | 36/60 |
| Public diagnostic items | 9/32 | 0/32 | 16/32 |
| Fully correct diagnostic query pairs | 0/16 | 0/16 | 0/16 |
| Diagnostic pairs with different responses to different queried keys | 4/16 | 1/16 | 0/16 |
| Terminated diagnostic answers | 32/32 | 32/32 | 32/32 |

Contrastive teaching gained **50 percentage points over the matched repetition
arm**, and 21.875 points over the parent on this public diagnostic. However,
**every contrastive query pair received the same answer for both keys**. The
student returned red for even suffixes and blue for odd suffixes, independent of
which key was queried or which key held that value. That is consistent with the
original TRAIN answer associations; this output pattern is not successful lookup.

A policy that emits one of the two supplied values for both keys scores exactly
50% on these balanced query pairs. The much lower global constant-answer baseline
(2/32) is not the relevant standard for demonstrating the mapping operation.
Do not characterize the 50% as rule mastery or proof that contrastive teaching
solved the problem.

The 90% item and 90% fully-correct-pair thresholds were not met. The original
30 examples were retained perfectly, but novel fixed practice fell short as
well. This is original-example retention, **not** multi-skill lifelong retention.
Neither arm was promoted; parent and both candidates remain preserved.

## Actual equality checks

The post-run verifier confirmed:

- Identical initial weight digest and frozen tokenizer in both arms.
- Exactly **300** updates and **2,400** new-example presentations in each arm.
- Exactly **8,120** new answer/EOS labels and **1,433** rehearsal labels per arm.
- Identical answer-target hashes and rehearsal-target hashes **at every update**.
- Rehearsal fraction `1433 / 9553 = 0.15000523395791898`.
- Strict checkpoint loading succeeded and final weights differed from the parent.
- Parent file and both candidate checkpoint hashes matched their recorded values.

Input tokens and training time were explicitly **not** matched:

| Cost | Fixed repetition | Contrastive |
| --- | ---: | ---: |
| Additional answer/EOS labels, including rehearsal | 9,553 | 9,553 |
| Input tokens | 111,645 | 111,545 |
| Training-loop seconds | 223.6549 | 196.7056 |

These times exclude baseline/final generation, loading, saving, validation and
data preparation. The repetition arm overlapped local regression testing for
part of execution; no wall-time efficiency claim is justified. Two arms added
19,106 supervised labels in total. Including the shared parent's 8,061 labels,
the experimental tree accounts for 27,167 labels; each candidate's individual
ancestry accounts for 17,614 labels. This excludes historical experiments.

## All public diagnostic continuations

Outputs below are literal decoded model continuations. All terminated.
Mapping order, value assignment and queried key are shown without repairing
either model's answer.

| Mapping | Query | Target | Repetition | Contrastive |
| --- | --- | --- | --- | --- |
| uv0=red0, wy0=blue0 | uv0 | red0 | green | red0 |
| uv0=red0, wy0=blue0 | wy0 | blue0 | green | red0 |
| uv0=blue0, wy0=red0 | uv0 | blue0 | green | red0 |
| uv0=blue0, wy0=red0 | wy0 | red0 | green | red0 |
| uv1=red1, wy1=blue1 | uv1 | red1 | gre1 | blue1 |
| uv1=red1, wy1=blue1 | wy1 | blue1 | gre1 | blue1 |
| uv1=blue1, wy1=red1 | uv1 | blue1 | gre1 | blue1 |
| uv1=blue1, wy1=red1 | wy1 | red1 | gre1 | blue1 |
| uv2=red2, wy2=blue2 | uv2 | red2 | 22 | red2 |
| uv2=red2, wy2=blue2 | wy2 | blue2 | 22 | red2 |
| uv2=blue2, wy2=red2 | uv2 | blue2 | 22 | red2 |
| uv2=blue2, wy2=red2 | wy2 | red2 | 22 | red2 |
| uv3=red3, wy3=blue3 | uv3 | red3 | gre3 | blue3 |
| uv3=red3, wy3=blue3 | wy3 | blue3 | gre3 | blue3 |
| uv3=blue3, wy3=red3 | uv3 | blue3 | gre3 | blue3 |
| uv3=blue3, wy3=red3 | wy3 | red3 | gre3 | blue3 |
| uv4=red4, wy4=blue4 | uv4 | red4 | green | red4 |
| uv4=red4, wy4=blue4 | wy4 | blue4 | green | red4 |
| uv4=blue4, wy4=red4 | uv4 | blue4 | green | red4 |
| uv4=blue4, wy4=red4 | wy4 | red4 | green | red4 |
| uv5=red5, wy5=blue5 | uv5 | red5 | green | blue5 |
| uv5=red5, wy5=blue5 | wy5 | blue5 | green | blue5 |
| uv5=blue5, wy5=red5 | uv5 | blue5 | green | blue5 |
| uv5=blue5, wy5=red5 | wy5 | red5 | green | blue5 |
| uv6=red6, wy6=blue6 | uv6 | red6 | 6 | red6 |
| uv6=red6, wy6=blue6 | wy6 | blue6 | 6 | red6 |
| uv6=blue6, wy6=red6 | uv6 | blue6 | 6 | red6 |
| uv6=blue6, wy6=red6 | wy6 | red6 | 6 | red6 |
| uv7=red7, wy7=blue7 | uv7 | red7 | green | blue7 |
| uv7=red7, wy7=blue7 | wy7 | blue7 | gre7 | blue7 |
| uv7=blue7, wy7=red7 | uv7 | blue7 | green | blue7 |
| uv7=blue7, wy7=red7 | wy7 | red7 | green | blue7 |

## Scope and conclusion

This single, paired, fixed-budget intervention improved diagnostic item scores
relative to repetition, but **did not teach query-dependent value selection**.
Learning input/output examples and producing familiar answer strings are distinct
from acquiring a reusable key/value-binding operation.

There is no evidence here that changing architecture or simply moving to Colab
would fix this failure. Conversely, this run does not prove that the fixed V2
architecture cannot learn the operation. Training coverage, inherited shortcut
learning, rehearsal composition, tokenization and optimization budget have not
been causally separated. No new architecture or paid training was attempted.

If further work is authorized, the next diagnostic should separate matching a
queried key from copying its associated value, and measure counterfactual TRAIN
practice as well as unfamiliar-key transfer. Do not tune on a protected exam.
No further remediation run is included in this comparison.

## Preserved artifacts and verification

Local raw reports, baseline responses, full token IDs, loss curves, runtime
records and native checkpoint binaries:
`runs/academy-balanced-comparison/`. Binaries remain outside Git.

SHA-256 identities:

| Artifact | SHA-256 |
| --- | --- |
| Parent checkpoint | `2b4e449bd36b896ee31765eff6f1a13c7d0f25f181831c23e56c78f629ae00ca` |
| Repetition checkpoint | `7d43aa8bdec8456bd6645d0554b1b8a0964f66e59ebc21e878d57d324a695872` |
| Contrastive checkpoint | `1979222a2b1a233e9236e3c0e542510991d9a4cf2665f63f32f125dcb43a3e19` |
| Frozen tokenizer logical digest | `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad` |
| comparison.json | `fc0b85892004d27bdae97ea13f2e8210507218fc9a87e6a34c98d1d379cfbf36` |
| before.json | `cca7a7efed712c27ffeb8ba1965a9824bc7c8aebf5c8413b269254939bdc0f1b` |
| repetition/report.json | `7a21d8460bc94e20615d5e443a17d62d4b05a7d4fd46f84540af3dbd06fd4e81` |
| contrastive/report.json | `db890f6254815d352eb68a297fa72b051860caa53e020515e9e43b2a7843ab07` |
| contract.json | `2ae59f7ec83651d34a39423635242cd52d9cda43932200bfa77a27fe7979028c` |

Environment: Windows, Python 3.14.7, Torch 2.15.0+cpu, fp32, one CPU thread.
Seeded sampling was used; the runtime did not enable Torch deterministic-
algorithms enforcement. Reproduction is not promised bit-identical on other
environments. No CUDA execution, hosted CI, grade completion or accepted-
checkpoint advancement is claimed.

Verification: **342 passed, 3 CUDA-only skips**; focused Ruff and staged whitespace
checks passed. The post-run data/hash checks above also passed.
