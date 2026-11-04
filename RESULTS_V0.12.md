# Mentra V0.12 — Matched-content structural-diversity experiment

**Outcome: RESEARCH-ONLY / NOT PROMOTED.** The official stable checkpoint remains **V0.3**. No GPU, paid teacher LLM or model-size increase was used.

## Motivation

The frozen V0.11b audit gave **0/768 complete two-event sentences** across four existing checkpoints. The post-hoc V0.11c matched-lexeme comparison showed performance collapsed when only the sentence format changed. V0.12 tests whether broader training-format exposure repairs that failure at unchanged model size. It does **not** demonstrate adaptive-LLM teaching or natural-language understanding.

## Preregistration and design

`BENCHMARK_V0.12_PROTOCOL.json` was frozen in GitHub branch `research/v0.12-structural-transfer` **before training or inference**, commit `ba46b5e87bc0b122c986fb3f4562f3a728d25393`. Frozen protocol hash: `c80b9b5313e3228513f3b8853ed3677fc9fb2e8649d89ddf9c265d27ddae810a`.

- Continue the original **254,592-parameter** causal byte-token Transformer. Start seed 1212 from previously retained V0.10 contrastive seed 1012 (`fe02a354d5a6f8ab4c4d1e01c9cee3bcecf1544ff3110925f3e7f26b62fa4b18` SHA-256), and seed 1213 from V0.10 contrastive seed 1013 (`aa97de83435a275d63343a7e83bfe35e91700a13be344a0da1090d27efd9c080`). Each arm *within a seed* starts from identical weights.
- Generate novel **five-character** synthetic actor/action words from the same nine-character alphabet. There are 96 training actor and action terms each, then 16 of each for validation and 16 for final testing, **with no exact overlap within or between seeds**, or with the previous 3–4-letter synthetic pools. Lexical length is new compared with earlier experiments and is an explicit limitation.
- The same semantic pairs, reversed event-order examples, individual question labels, and random sampling schedule appear in both arms. The **restricted** arm always uses one short sentence format; the **diverse** arm draws from eight pre-registered short forms. Their sentence lengths, token exposure and formats differ despite identical update and batch counts.
- Each arm: **400 CPU optimizer updates**, batch size 16, AdamW learning rate **0.00012**; training schedule **60% new role questions, 10% old order, 10% old grammar, 10% old QA, 5% copying and 5% language**. Validation at steps 100, 200, 300 and 400.
- Validation and one-time final testing have **four equally weighted families** each (spatial, separator, identifier, sequence); the exact templates differ across the stages and were not previously used as complete formats in V0.9–V0.11b. Each split contains 16 pairings × original and counterfactual-swapped order × 4 families = **128 distinct sentences**, with four questions per sentence.
- Checkpoint rank **(worst validation family complete-sentence accuracy, overall validation complete-sentence accuracy, weakest individual role accuracy)**, subject to old QA, copy, V0.8 grammar, V0.9 order and language-loss retention thresholds. Source checkpoint remains selected if no eligible improvement. The independent final test was evaluated only after both arms' weights were selected.
- The protected final-test families have now been exposed by this completed experiment and **must not be reused** for future checkpoint selection or tuning.

## Exploratory pilot — not included in the corrected comparison

Seed **1210**, 80 updates per arm with checks at 40 and 80; uses an independent synthetic lexicon and **does not evaluate the final test**. Restricted-format checkpoints failed retention and were rejected. The diverse-format checkpoint at step 80 passed retention and increased the weakest validation role accuracy from **0.1250 to 0.1953**, but still achieved **0/128** fully correct validation sentences. That narrow, rehearsal-safe signal justified a bounded two-seed experiment; it did not imply four-way rule mastery.

## Corrected held-out final results

| Starting source | Restricted format | Diverse formats | Notes |
|---|---:|---:|---|
| V0.10 contrastive seed 1012 → V0.12 seed 1212 | **0/128** (0.0%) | **5/128** (3.9%) | Restricted source unchanged; diverse selected at update 100 |
| V0.10 contrastive seed 1013 → V0.12 seed 1213 | **0/128** (0.0%) | **0/128** (0.0%) | Restricted selected at update 400; diverse fell back to unchanged source |

**Neither corrected student meets the preregistered readiness floors**: worst final-test family ≥25% fully correct, overall ≥50%, each role ≥60%, plus retention. In seed 1212, diverse-format final successes were **3/32 spatial**, **1/32 separator**, **1/32 identifier**, and **0/32 sequence**. Every other corrected arm scored zero all-four-correct sentences in each final family.

### Selection and forgetting

- Seed 1212 restricted: source selected, **best step 0**; baseline had 1/128 complete validation sentences but no eligible checkpoint improved its rank. Diverse: selected **step 100** with **3/128** validation complete, compared with 1/128 for the source; old-skill validation retention passed.
- Seed 1213 restricted: selected **step 400** on secondary weakest-role validation accuracy; still **0/128** complete validation and final. Diverse: **no trained checkpoint passed retention**; the original source remained selected.
- In the seed 1213 diverse arm, update 400 scored **20/128** validation complete and achieved 6.25% on its worst validation family, **but failed retention**. Old QA `Who?` fell **1.00 → 0.75**, V0.8 grammar `Who?` fell **0.8125 → 0.53125**, and old order-skill performance also deteriorated. This is precisely why the highest raw new-skill score was **not** accepted.
- Final original QA still scored 11/12 or 12/12 for each selected research arm's `Who?`, and 12/12 for `Action?`; these old final results are descriptive, not checkpoint-selection criteria.

## Interpretation and limitations

**Verified:** In one corrected seed, diverse training increased complete-sentence final accuracy from 0/128 to 5/128 and improved multiple individual-role scores. The other seed did not replicate the full-sentence gain under retention gates. **No candidate reliably applies all four selection rules to unseen sentence forms.**

**Hypothesis:** The student still learns narrow template-dependent cues rather than stable event-role representations. Internal mechanism remains unproven.

**Limitations:** Two corrected starting checkpoints, synthetic pseudo-words, new five-character lexical length, correlated event-order pairs, only four final formats, different sequence/token lengths between arms, and selection often falling back to a secondary metric because worst-family performance remained zero. Equal optimization steps **do not** imply exactly equal token compute. No claim of statistical significance, broad comprehension or teacher-LLM advantage.

**Decision:** Preserve V0.3 as stable; save only valid new research weights and complete JSON reports. Do **not** purchase GPU resources or keep training against the exposed V0.12 held-out templates. The next milestone must directly investigate catastrophic forgetting versus transfer, ideally with a more efficient method for retaining old skills and a fresh preregistered benchmark.

## Reproduction and artifacts

With the complete V0.10 recovery baseline restored per `ARTIFACT_HANDOFF.md`:

```bash
python -m pytest -q tests/test_transfer_curriculum.py
python -m mentra.transfer_curriculum --seed 1212 --init-from checkpoints/seed1012/mentra-v0.10-contrastive.pt --output-dir checkpoints/seed1212 --report reports/transfer_v0.12_seed1212.json
python -m mentra.transfer_curriculum --seed 1213 --init-from checkpoints/seed1013/mentra-v0.10-contrastive.pt --output-dir checkpoints/seed1213 --report reports/transfer_v0.12_seed1213.json
```

All commands require the frozen `BENCHMARK_V0.12_PROTOCOL.json` in the repo. Output paths must be new because the experiment refuses to overwrite existing reports/checkpoints.

All **95 automated regression tests passed** locally (seven V0.12 tests added). A separately preserved **incremental ZIP** contains only the new selected V0.12 weights, the pilot and corrected machine JSON reports, the frozen protocol, source hashes and SHA256 checksums; it references but does not duplicate the V0.10 recovery baseline. No new full-history Library archive was created.
