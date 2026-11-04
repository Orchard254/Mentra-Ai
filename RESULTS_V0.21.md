# Mentra V0.21 — Fresh structural transfer under matched learning rates

**Status:** Completed CPU-only research. **No candidate passed the precommitted two-family structural-transfer gate; independent final test not evaluated; no model weights saved or promoted.** The official release is still V0.3.

## Question and preregistration

V0.20 showed that reducing AdamW learning rate from `0.00035` to `0.00010` improved *in-sample* four-question learning and reduced catastrophic old-skill regression. The independent question here was whether that benefit also transfers to **new arrangements of previously known formatting elements** and **new actor/action combinations**, without harming older QA, grammar, event-order, copying or language skills.

The V0.21 protocol `BENCHMARK_V0.21_PROTOCOL.json` was committed to the research branch **before training/inference** (commit `52faa0bcc75b92d7138f04def137c2c1818b2adf`). Frozen self-hash: `dcc1e23ea8623b78b94c2b6ebaf6cd5c7736746ec7a52cc0a3a3978b67abadbd`. Source code SHA-256 `127216ff23b2efc88df4429b0888ff41a514b570e2f6d62c7a4d09a128209fbf`. Source model: unchanged V0.10 research contrastive checkpoint, SHA-256 `fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18`.

Two optimizer seeds (**2120**, **2121**) each compared *original LR* `0.00035` against *reduced LR* `0.00010`. Within each seed, the source weights, semantic examples, **exact same ordered 120 minibatches**, old-skill rehearsal (72 new-task and 48 rehearsal updates), batch size 16, AdamW, clipping norm 1, and evaluation checkpoints (40/80/120 updates) were held constant. New-task training reused V0.19's four original training templates and V0.17's two source semantic pairs. **Only LR changed.** Two new validation templates were deliberate unseen recombinations of familiar training punctuation and labels; no previous V0.18/V0.19 validation or final templates were recycled. Freshly reserved cross-pair combinations used the same familiar five-letter actor/action words, not new vocabulary. The two independent final templates and pairs were committed before training but were never passed to a model scorer.

Validation tests required all four generated first/last actor/action answers correct for each complete sentence. They comprised eight recombined semantics in the known base format, eight seen semantics across novel formats, and **16 recombined semantics across two novel formats**. Candidate selection required old-skill retention and **at least 2/16 complete novel recombined sentences, including at least one in each of the two structural formats**. The best candidate otherwise remained the unchanged step-0 model. That per-format requirement prevented a seemingly impressive score concentrated in one template from being called generalized transfer.

## Results, full four-answer correctness

| Seed | Rate | Step | In-sample /16 | New pairs, familiar format /8 | Seen pairs, new formats /8 | New pairs, new format 1 /8 | New pairs, new format 2 /8 | Old-skill retention |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2120 | Original | 40 | 0 | 0 | 0 | 0 | 0 | **FAIL** |
| 2120 | Original | 80 | 0 | 0 | 0 | 0 | 0 | **FAIL** |
| 2120 | Original | 120 | 8 | 3 | 1 | 0 | 0 | **FAIL** |
| 2120 | Reduced | 40 | 8 | 7 | 3 | **7** | **0** | **PASS** |
| 2120 | Reduced | 80 | 13 | 8 | 4 | **8** | **0** | FAIL |
| 2120 | Reduced | 120 | 12 | 8 | 3 | 6 | 0 | FAIL |
| 2121 | Original | 40 | 0 | 0 | 0 | 0 | 0 | **FAIL** |
| 2121 | Original | 80 | 0 | 0 | 0 | 0 | 0 | **FAIL** |
| 2121 | Original | 120 | 3 | 1 | 0 | 0 | 0 | **FAIL** |
| 2121 | Reduced | 40 | 13 | 7 | 4 | **7** | **0** | FAIL |
| 2121 | Reduced | 80 | 13 | 8 | 4 | **8** | **0** | **PASS** |
| 2121 | Reduced | 120 | 13 | 8 | 4 | **8** | **0** | **PASS** |

At step 0, the unchanged source scored **0/16** training, **1/8** familiar-format recombinations, **0/8** seen-pair novel formats, and **0/16** recombined-pair novel formats.

The **first** newly composed template, `{a1}:{b1} > {a2}:{b2}.`, was answerable for **8/8** unseen-pair sentences at the reduced rate (seed 2120 step 80; seed 2121 steps 80 and 120). The **second**, `A:{a1}/{b1}; B:{a2}/{b2}.`, scored **0/8** throughout, including when its underlying pairs were already part of training. The same stark split was visible in the seen-semantics novel-format control (format 1 up to 4/4; format 2 always 0/4). This indicates **format-specific transfer**, not robust structure invariance. Both templates were new exact strings, but their constituent punctuation and labels had appeared in training; success on format 1 does not imply generalized English understanding.

Original-rate training failed old-skill retention at every checked step for both seeds and never completed any new-format sentence. The reduced-rate arm had a retention-safe window at step 40 for seed 2120 and steps 80/120 for seed 2121, but **every reduced-rate candidate failed the required second-format accuracy**. The diagnostic also preserved reduced-rate retention regressions at later seed-2120 steps; passing at one step cannot be extrapolated to all subsequent training.

**Selection result:** 0 of 4 seed/arm runs yielded any retention-safe, two-format-competent candidate. Every selected checkpoint stayed **step 0**. The preregistered final-test gate did not open; `independent_final_examined=false` in the raw report. **No final accuracy exists and none should be inferred.** V0.19's independent final split was also left untouched.

## What this establishes—and does not

- **Verified narrow finding:** At identical training exposure, reduced LR permitted much better small-sample in-sample learning, familiar-word recombination, and transfer to *one* unseen combination of known separators/cues, while sometimes retaining earlier skills.
- **Verified negative finding:** This was *not* robust across a second held-out format. Merely recombining known punctuation in a slightly different way remained enough to break the four-answer task completely.
- **Not established:** broad syntax generalization, unseen-word transfer, causal understanding, continual-learning stability beyond 120 updates, or a new deployable Mentra version. Only two correlated optimizer seeds share one pretrained source, a handful of actor/action words, and very short synthetic sentences. We cannot distinguish learned positional parsing from template heuristics using these results alone.

## Scientific next step

Before expanding compute or architecture, isolate the structural feature that separates successful `{a1}:{b1} > {a2}:{b2}.` from failing `A:{a1}/{b1}; B:{a2}/{b2}.`: prefix labels, delimiter type, spacing, and mixed cues. **Do this on training-only ablations**, not by repeatedly adjusting training to V0.21's now-exposed validation results. Freeze a truly new family-balanced validation/final split for any subsequent checkpoint selection. Keep strict per-old-role retention gates and make no model promotion until transfer repeats across several independent structures.

## Reproduction and artifacts

```bash
python -m pytest -q tests/test_structural_rate_v021.py
python -m mentra.structural_rate_v021 --protocol BENCHMARK_V0.21_PROTOCOL.json --output benchmarks/v0.21_local_reproduction.json
```

The script refuses to overwrite an existing report, verifies code/source/checkpoint against the immutable protocol, and saves **no** model weights. Machine-readable measurements and old-role failures are in `benchmarks/v0.21_structural_rate.json`. Source checksum remains unchanged. No GPU, external teacher, or additional Library recovery archive was required. Official stable V0.3 is unchanged.
