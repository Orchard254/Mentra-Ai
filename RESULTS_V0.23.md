# Mentra V0.23 — Low-cost position-shift teaching diagnostic

**Status (2026-11-04): COMPLETED, EXPLORATORY CPU STUDY. No new checkpoint or release.** Official V0.3 unchanged.

## Why this experiment

V0.21's reduced learning rate could solve a narrow previously unseen punctuation composition, but failed a second composed format. V0.22b's archival baseline found the original V0.10 research model solved no full four-role examples in its format factorial. Instead of retraining a large number of confounded formatting conditions, V0.23 isolates **leading-space displacement** of an otherwise identical two-event string.

The intervention changes the absolute token position of the same words and separators, not the four correct answers. A positive signal would motivate more rigorous position/format-invariance research; it is not a test of general language understanding.

## Procedure and provenance

- Source research weights: archived V0.10 seed1012 contrastive, original SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- Research protocol was frozen to GitHub **before executing training**, commit [`a3bf8cc`](https://github.com/Orchard254/Mentra-Ai/commit/a3bf8cc50fdba4b0e24c309df572669b8b5c19f2), SHA-256 self-hash `192f2e30cefbb9bbeeddc5e6a12f7c47a51ed95163d59ff1bcbbaf8313a6db3`.
- Source script: `mentra/position_probe_v023.py`, SHA-256 `eb89e820eb56700180b9e295ca43e7f50b015d2b25cf125cf33b8bcfaa879fa0`.
- Original archival data and model modules were reused locally. CPU PyTorch 2.10.0+cpu, 2 threads.
- Two optimizer seeds, **2301 and 2302**. Both arms started from exactly the same source checkpoint and shared all semantic examples, rehearsal samples, AdamW rate `0.0001`, batch size `16`, 80 gradient updates and global grad clipping `1.0`. **Only new-task leading-space policy changed.** Fixed: 0 leading spaces. Variable: random 0–3 leading spaces.
- Replay schedule: 70% new task / 15% old order / 10% old QA / 5% copying. Both arms used the same replay samples by seed. Fixed update budgets are **not** identical FLOPs because extra leading spaces change sequence lengths.
- Semantic train pool: two five-letter word quadruples and both order orientations (= four complete sentences in the unpadded base form). The training words and base punctuation were exposed in earlier experiments; this is not a new independent benchmark.
- Diagnostics were assessed at the end of 80 updates, with no checkpoint selection: base form (training examples), heldout four- and five-leading-space offsets on the trained pairs, and four-space offsets on two new **combinations of known words**. Every sentence was scored correct only if **all four answers** (first/last actor and first/last action) were exactly correct.
- All evaluation prefixes (4/5) and full cross-pair sentences were withheld from this experiment's training stream; they are exposed after this report, and **must never be recycled as independent final tests**. No historical final set was accessed.
- Old-skill checks covered only small sentinel slices of earlier order/QA/copy validation, not the complete strict historical per-role retention gate.

## Results: complete four-answer sentences

| Seed | Teaching method | Base training /4 | Seen pairs, +4 spaces /4 | Seen pairs, +5 spaces /4 | New word combinations, +4 spaces /4 |
|---|---|---:|---:|---:|---:|
| 2301 | Fixed-position | 4 | 0 | 0 | 0 |
| 2301 | Varied-position | 4 | **2** | **2** | **1** |
| 2302 | Fixed-position | 4 | 0 | 0 | 0 |
| 2302 | Varied-position | 4 | **1** | **2** | **1** |

The unchanged source checkpoint scored **0/4 fully correct** in the base format and every shift/combinatorial probe. Aggregated over two seeds, varied-position versus fixed-position training scored **3/8 vs 0/8** at +4 spaces, **4/8 vs 0/8** at +5 spaces, and **2/8 vs 0/8** for the unseen known-word combinations at +4 spaces. These seeds are not independent model initializations; the source weights are shared.

Per-role errors remain substantial. On the +4-space trained-pair probe, the varied arm was correct on first actor **8/8**, last actor **8/8**, first action **3/8**, and last action **8/8** across both seeds. The main residual weakness is **first-action extraction** under the shifted format.

The old-skill sentinel checks did not show copy regression (**12/12 exact** across the source and all four trained arms), but other prior roles were poor at baseline: old order `last_who` was **0/8** and original QA `action` was **0/8**. Therefore, the limited probes cannot support a meaningful preservation claim. No candidate satisfies a full strict retention gate.

## Interpretation and next decision

**Measured narrow result:** Teaching positions 0–3 instead of always position 0 improved this model's ability to produce all four answers with unseen 4- and 5-space shifts, at a matched optimizer-update budget in both tested seeds. Fixed-format training memorized all four base sentences yet completed none at shifted prefixes. **Position brittleness is at least one plausible contributing issue.** It is not proven to be the cause of V0.21's labels/slashes/semicolon failure, because those differences also change character identities and local delimiters.

**Do not promote**: 1–2 complete answers out of four shifted sentences per seed is weak absolute generalization; task vocabulary and semantics are tiny and synthetic; distinct seeds only alter optimization randomness; previous semantic/format exposure limits independence; replay retention checks are incomplete. No weights were persisted.

**Next efficient gate:** In a distinct future study, isolate role-cue generalization from position changes with *length-matched* structural controls and a new lexical/semantic split. Freeze full per-role old-skill gates and independent final families first. Require consistent complete-sentence gains across at least three separate source initialization checkpoints before considering model promotion or growth. Do **not** rerun V0.23 on its now-exposed holdouts as if they were new independent evidence.

## Machine artifact

`benchmarks/v0.23_position_probe.json` preserves both seeds, training-schedule hashes, all role counts, small historical retention sentinels and baseline. Raw machine report SHA-256: `33bb2586f7212c93ff5cfefd2415537639d99d920154153f3bd37c5c8bee9579`.

No official model, research weight or checkpoint file was overwritten or saved.
