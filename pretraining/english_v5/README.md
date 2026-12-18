# English Pretraining Corpus V5.0 — isolated Mentra run

This is a fresh-weight causal-language-model experiment, separate from the accepted Academy lineage.

## Initialization boundary

- Neural-network parameters are randomly initialized by LanguageModel(LanguageConfig.foundation()) with seed 42.
- No accepted checkpoint is loaded, read, uploaded, restored, or used as a parent.
- The run does not read or write output/academy/ledger/accepted.json and does not promote its result.
- Tokenization uses the committed standalone Mentra frozen ByteBPE fixture at tests/fixtures/mentra-frozen-tokenizer.json. It is a tokenizer artifact only; it contains no neural-network weights. This avoids the slow Python-time BPE fitting path and preserves Mentra's 4,096-ID interface.
- V5 training documents are checked for exact byte-round-trip through this tokenizer.

## Source scope

Only train.jsonl (202 documents) is optimized. validation.jsonl (26 documents) is mapped to Mentra development evaluation. test.jsonl (20 documents) is mapped to sealed and is never used by the optimizer or development evaluator. The separate worked-reasoning auxiliary JSONL streams and legacy archive are deliberately excluded from this first run.

The importer validates the original ZIP SHA-256, manifest version, record schema, split labels, content hashes, duplicate text, and expected split counts. Its authorization receipt records user-requested internal training; it is not a third-party redistribution licence.

## Run

    python scripts/pretrain_english_v5.py --dry-run --device cuda
    python scripts/pretrain_english_v5.py --device cuda --steps 10000 --eval-every 50 --batch-size 1 --sequence-length 512

Note: since V6 support, the script auto-detects the corpus from the archive and
defaults to English-only training with a curriculum development holdout. To reproduce
this V5 run, pass `--archive pretraining/english_v5/english_pretraining_corpus_v5.zip`
(V5 has no curriculum documents, so the new defaults do not change its stream).

The 10,000 steps are a hard ceiling, not a target. Foundation training warms up for 2% of the maximum step budget, capped at 100 steps, then uses validation-driven learning-rate reductions (halve after three evaluations without a meaningful improvement). It stops after ten such evaluations without improvement. Every strict development-loss minimum is retained; run.json and pretraining_receipt.json point to the best checkpoint, while latest.json continues to identify the latest recovery checkpoint. The sealed test remains untouched.

Outputs are candidate-only under output/pretraining/english-v5-adaptive/. The output contains the native Mentra checkpoint, run report, tokenizer identity, source receipts and initial/final weight hashes. It must pass separate sealed evaluation and regression review before any promotion is considered.

## Corpus limitation

The V5 main training split contains 29,401 words. This is useful for a small pipeline/learning experiment, not enough for complete general-purpose language pretraining.
