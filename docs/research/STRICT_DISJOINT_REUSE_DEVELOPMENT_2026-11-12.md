# Mentra native learning — disjoint-input reuse diagnostic

**As of 12 November 2026 · development-only, NOT independently confirmed**

## Why this experiment was necessary

PR #34's original two-skill comparison trained `actor` and `recipient` on some **identical source sentences** with different questions. Although the second skill did not replay the earlier actor *labels*, it did see prior raw inputs again. That invalidates the stronger claim of strict old-example-free learning.

This follow-up changes the data protocol and improves the native trainer's provenance checks. It does **not** change the neural reuse algorithm, adapt any past source weights, select a finished AI, or open any sealed evaluation seed. The experimental signed-gate alternative was tested separately and is **not proposed for integration**.

## Locked developmental comparison

- Original native `MentraLM` with two causal blocks, width 48 and context 88; base weights learned from scratch using **only old-skill training sentences** for 500×24 next-byte updates. This is not the original official V0.3 checkpoint.
- 14 supplied names, four verbs and active/passive clauses, shuffled into **nonoverlapping raw-sentence sets**: old train 504; new train 504; old val 72; new val 72; old/new reserved tests 144 each. The reserved tests were **not scored**.
- Actor skill: rank-8 native MLP corrections, rank-8 causal attention, rank-32 trainable output readout; train up to 700 optimizer steps, batch 16, AdamW .015, 90% free-generation exact-match qualification on two consecutive evaluations 50 updates apart.
- Recipient new skill: cloned identical actor model and identically initialized current-skill adapters; reuse arm uses existing trained positive sigmoid gate, off arm sets `model.reuse=False` with the same stored models and trainable parameter count. Both see **only their new 504 sentence set**. Source and previous actor neural weights are frozen and checked unchanged.
- Existing heavily inspected development seeds 722/723 only; results are not independent replication. Each task ID and its correct actor/recipient labels are explicitly supplied.
- Exact-match decoder uses greedy **12-byte** cap, sufficient for all gold answers (max four alphabetic bytes plus newline). This changes the cost of scoring obviously wrong long generations, not which outputs match the gold. `batch_greedy` agrees with the reference greedy decoder on the original regression tests.

## Actual two-seed result

| Dev seed | Actor prerequisite | No-reuse recipient | Positive-reuse recipient |
|---|---:|---:|---:|
| 722 | qualified at **400** updates, 69/72 val | **not qualified after 700**; 53/72 | qualified at **450**, 72/72 |
| 723 | qualified at **350** updates, 67/72 val | qualified at **400**, 67/72 | qualified at **300**, 69/72 |

**Evidence:** raw per-checkpoint learning curves (including CPU and supervision costs) in [`benchmarks/native_disjoint_positive_reuse_dev_722_723.json`](../../benchmarks/native_disjoint_positive_reuse_dev_722_723.json). The existing positive-reuse and no-reuse algorithms were unchanged by the separate signed-gate experiment; the recorded arms use identical positive-gate semantics and shared initialization on the same seeds.

**Conclusion:** Under the strictly disjoint-input *development* protocol, positive reuse outperformed no-reuse on both exposed seeds. This is a useful lead toward neural feature reuse. It is **not** proof that later skills are progressively cheaper in total (actor 400 → recipient 450 on seed 722), nor does it meet the five-new-skills/two-families requirement. The training task families and role labels are still synthetic and privileged, and old representations remain structurally frozen. No independent/unseen final test has been opened.

## Engineering safeguard: cross-checkpoint provenance

The current neural trainer previously compared only each new skill's `prompt` strings within its manifest. `"Asha helps Omar. Who acts? "` and `"Asha helps Omar. Who receives? "` therefore passed those checks even though their raw sentence was identical.

The new opt-in `--strict-disjoint` mode requires a **`source_text`** string in every JSONL row, exactly matching a substring of its prompt. The trainer hashes these source strings (not question suffixes), refuses duplicates across train/val/test and new skills, and stores only their hashes in checkpoint metadata. On `--resume`, it checks the previous checkpoint's hash inventory **before any optimizer update**, without loading previous raw examples. A checkpoint without verifiable prior inventory cannot be retroactively certified; strict resume fails closed. Existing checkpoint behavior stays unchanged unless the flag is explicitly enabled.

A cryptographic hash prevents accidental loss of exact-source identity, **not intentionally mislabeled data**, semantically equivalent paraphrases, hash-dictionary inference, source-corpus leakage before the first skill, or full native model provenance. For strong science, all generated examples and upstream pretraining inputs must also be separately audited and kept off the sealed evaluation split. Do not claim that non-strict runs are free of raw-example overlap.

## Reproduction

From the original private checkout with CPU PyTorch (no GitHub Actions required):

```bash
OMP_NUM_THREADS=2 PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v
OMP_NUM_THREADS=2 PYTHONPATH=. python -m scripts.benchmark_disjoint_reuse_dev \
  --seeds 722 723 --output artifacts/native_disjoint_reuse_dev.json
```

The full current local Python test suite passed **38/38**: 31 existing native/attention tests plus seven new strict-provenance regressions, including deliberate repeated-source leakage and missing prior-checkpoint evidence. **No official model checkpoint was promoted**.

## Next scientific gate

Lock a larger study with different rule mechanisms and fresh permitted development seeds; source pretraining must exclude new-task text, and old/new train/validation/test content must be disjoint. Compare equal old+new portfolios, track old task retention and all labels/CPU/stored parameters, and verify the first skill qualifies before measuring forward transfer. Do not use protected cohort 64801–64805 or claim general-purpose learning from this role-binding result.
