# Mentra V0.11b — Frozen fresh-format audit

**Status: CLOSED as a diagnostic; research-only. No model training or promotion.** The official stable checkpoint remains V0.3. Four pre-existing V0.10 research checkpoints were evaluated without optimizer updates, teacher calls, GPUs, or new weight files.

## Question

Does the apparent V0.10 improvement in answering four questions about two-event sentences survive *fresh* structural families, fresh vocabulary, and a checkpoint-ranking rule that penalizes failure on any one family?

**Short answer: no. All four candidates scored 0/192 completely correct sentences each on the fresh final split, despite nonzero individual-question accuracy.**

## Preregistration and frozen boundaries

The training-free audit protocol, its exact four-family stage templates, its lexical split hashes, scoring, and readiness thresholds were written to `BENCHMARK_V0.11b_PROTOCOL.json` and committed to branch `research/v0.11b-frozen-format-audit` **before any model inference on the new split**. The reproducible protocol checksum is:

`e8e374ebb99c1e26d86d5cfcaeed83afa85242d582222dabe5fe701e903098dd`

The initial CLI dry run caught a JSON tuple/list round-trip validation bug. That was fixed in source and tested before the first successful audit. **The protocol contents, evaluation templates, vocabulary and thresholds were not altered.** A separate two-word synthetic-test edge case was also fixed before freezing the protocol to avoid duplicate reversed sentences.

- Two new evaluation word seeds (1112 and 1113), with no actor/action lexeme overlap between seeds, validation/final splits, or prior V0.5–V0.10 lexical pools.
- Four **predefined structure families**: labeled positions, connective sequence, compact separators, and temporal descriptions. Each family has an untouched validation format and a distinct final format, each unseen as an exact structure in V0.9–V0.10.
- Per checkpoint and split: 24 two-event lexical pairs × both event orders × four families = **192 rendered sentences**. Each sentence has first actor, last actor, first action and last action exact-answer questions (**768 correlated predictions**).
- Two saved research checkpoints from seed 1012 and two from seed 1013 (ordinary versus contrastive). No fresh training; those checkpoints were selected during V0.10, not here.
- Rank on **validation only** using (1) worst-family complete-sentence accuracy, (2) overall complete-sentence accuracy, then (3) weakest individual role accuracy. Final split evaluated only after the validation preference was recorded. No new checkpoint was actually selected or saved.
- *Readiness flag only:* minimum family ≥25% complete, overall ≥50% complete and every role ≥60% correct. This is not a promotion gate because it omits old-skill retention. No evaluated model met it.

## Results

| Original V0.10 source | Frozen validation: all four correct | Fresh final: all four correct | Fresh final: last actor correct |
|---|---:|---:|---:|
| Seed 1012 — ordinary | 14/192 (7.3%) | **0/192 (0.0%)** | 8/192 (4.2%) |
| Seed 1012 — contrastive | 18/192 (9.4%) | **0/192 (0.0%)** | 3/192 (1.6%) |
| Seed 1013 — ordinary | 27/192 (14.1%) | **0/192 (0.0%)** | 3/192 (1.6%) |
| Seed 1013 — contrastive | 16/192 (8.3%) | **0/192 (0.0%)** | 7/192 (3.6%) |
| **All four candidates** | **75/768 (9.8%)** | **0/768 (0.0%)** | **21/768 (2.7%)** |

*Counts for each family and individual question are preserved in the machine JSON report; the examples are paired and correlated, not 768 independent task instances.*

### Format-family decomposition

| Evaluation format family | 1012 ordinary | 1012 contrastive | 1013 ordinary | 1013 contrastive |
|---|---:|---:|---:|---:|
| Validation — labeled | 0/48 | 0/48 | 0/48 | 0/48 |
| Validation — connective (`, next …`) | 14/48 | 16/48 | 23/48 | 14/48 |
| Validation — compact | 0/48 | 0/48 | 0/48 | 0/48 |
| Validation — temporal | 0/48 | 2/48 | 4/48 | 2/48 |
| **Every final family** | **0/48 each** | **0/48 each** | **0/48 each** | **0/48 each** |

**67/75 fully correct validation sentences occurred in the single connective format.** Worst-family validation success was zero for *every* candidate. The validation-preferred arm was contrastive for source seed 1012 and ordinary for 1013, which does not establish a robust winner.

The independent final-family failures are more pronounced than the original V0.10 testing gap. Individual answers did not vanish: for example, final-test **last-action** accuracy ranged from 48/192 to 116/192. But final-test **last-actor** accuracy was only 3–8/192, making whole-sentence mastery impossible in this sample.

## Scientific interpretation

- **VERIFIED FACT:** The previously reported improvement is highly sensitive to sentence structure. None of the four research checkpoints robustly applies the complete four-way conditional role rule to this fresh balanced test.
- **HYPOTHESIS:** The student may be exploiting local position/punctuation/token patterns instead of consistently representing event identities and role mappings. This test does not identify an internal causal mechanism.
- **LIMITATION:** Four fixed pairs of related templates, synthetic words, 64-byte context, reused paired lexical content across families, only two source seeds. The final formats are now **exposed** after this audit; they must never be reused to select or tune future checkpoints.
- **DECISION:** Do not promote V0.10 or V0.11b, scale model size, or buy GPU compute. Before more full-length training, develop a genuinely new, preregistered rule-based training/evaluation protocol with separate calibration, checkpoint-selection and final-test families; use a family-floor objective and retain earlier abilities.

## Reproduction

Requires the previously preserved checkpoint archive (weights are ignored by Git). Restore it using `ARTIFACT_HANDOFF.md`; from the repository root:

```bash
python -m pytest -q tests/test_structure_benchmark.py
python -m mentra.structure_benchmark \
  --protocol BENCHMARK_V0.11b_PROTOCOL.json \
  --report reports/format_audit_v0.11b.json
```

The audit ran on CPU in **15.58 seconds**. The original checkpoint SHA-256 hashes are stored in `reports/format_audit_v0.11b.json`. The one-time machine-readable audit is committed as `benchmarks/v0.11b_frozen_audit.json` for transparent verification; the original runtime report under ignored `reports/` remains local. No new trained weights exist for V0.11b; no new Library backup is needed.
