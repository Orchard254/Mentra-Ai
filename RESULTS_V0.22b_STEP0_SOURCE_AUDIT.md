# Mentra V0.22b — Verified archived source, step-0 factorial baseline

**2026-11-04 | Measured source-only diagnostic; NOT a completed V0.22b training run.**

## Recovery and integrity

- Library artifact `Mentra Research Artifacts/mentra-ai-v0.10-research.zip` materialized into a local working directory; 116 ZIP entries.
- Archived source: `mentra-ai/checkpoints/seed1012/mentra-v0.10-contrastive.pt`.
- Source SHA-256 independently verified: `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.
- Recovered `BENCHMARK_V0.22b_REPAIRED_PROTOCOL.json` self-hash independently verified: `7db57d6cd48ff6f1035ad31cacbf7e288289c89ebe9bf3f0155d0ed1f31e4ae5`.
- **Original V0.22b executable source code with frozen hash `bcded24d5fb7d1d356285af582016dc237ff69e9045e725d9861e979761cc323` not located.** No complete, frozen V0.22b run has occurred.

## Actually executed

Loaded the archive's original V0.10 contrastive research checkpoint on CPU using archive-native `load_model`; scored eight V0.22b factorial templates and four recorded positive training controls using archive-native `mentra.order_curriculum.evaluate`. Each cell comprised two source semantic pairs in both order orientations (= 4 sentences, 16 questions). All answers were greedy, max 9 bytes, without training or any additional model update. Every sentence was scored all-four-correct; no fresh validation/final split scored. CPU PyTorch 2.10.0+cpu.

| Format | Complete | First actor | Last actor | First action | Last action |
|---|---:|---:|---:|---:|---:|
| L0_S0_J0 | 0/4 | 0/4 | 3/4 | 1/4 | 2/4 |
| L0_S0_J1 | 0/4 | 1/4 | 3/4 | 1/4 | 3/4 |
| L0_S1_J0 | 0/4 | 1/4 | 2/4 | 0/4 | 0/4 |
| L0_S1_J1 | 0/4 | 1/4 | 3/4 | 0/4 | 0/4 |
| L1_S0_J0 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| L1_S0_J1 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| L1_S1_J0 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| L1_S1_J1 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |
| Positive control 0 | 0/4 | 1/4 | 3/4 | 1/4 | 3/4 |
| Positive control 1 | 0/4 | 1/4 | 2/4 | 0/4 | 0/4 |
| Positive control 2 | 0/4 | 0/4 | 0/4 | 0/4 | 2/4 |
| Positive control 3 | 0/4 | 0/4 | 1/4 | 2/4 | 0/4 |

**Key interpretation:** There is no complete four-question competence in the starting research checkpoint on any probed format. The differences in individual answers are descriptive only; they do not explain why V0.21's trained model succeeded on only one composed syntax family. The eight factor cells reuse known semantics, and labels/length/absolute positions change simultaneously.

## Next justified action

1. Restore the exact original V0.22b experiment module if possible and verify the frozen code hash and training minibatch hashes.
2. If that cannot be recovered, author a clearly labeled **new** protocol and code revision before *any* training. Do not label reconstructed code as an exact execution of frozen V0.22b.
3. Under the new version, use identical 120-step training schedules for two optimizer seeds; measure step 0 and step 120, each individual question role and all-four correctness, plus old-skill retention.
4. Stop without promoting any weights; design new untouched validation/final families only after diagnosing the format failure.

**No training carried out in this session; no released weights modified.**
