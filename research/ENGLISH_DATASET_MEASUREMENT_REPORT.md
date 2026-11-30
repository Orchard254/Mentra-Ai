# English curriculum dataset measurement — V1 gate (2026-11-30)

**Status:** read-only measurement. No training run, no model-size commitment, no checkpoint change.
Accepted student `c91a3c2d…` remains frozen (checkpoint file SHA `9595fb7f…e558c`).

## Scope and adaptation

The requested Colab script used `dataset/curricula/English` and a HuggingFace `tokenizer.json`.
Those paths do not exist in this checkout. The local equivalents are:

- corpus: `datasets/curricula/english/`
- tokenizer: the frozen 4,096-ID ByteBPE stored inside the accepted checkpoint, loaded with
  `tokenizer_from_state`
- loader: `src/mentra/data/documents.py::load_documents`

Counts therefore use Mentra's real tokenizer and real loader, not an approximate word count.

## Measured facts

| Measure | Value |
|---|---:|
| Raw files with `.txt/.md/.jsonl/.csv/.tsv` | 1,782 |
| Raw bytes | 27,177,763 (25.92 MiB / 27.18 MB decimal) |
| Loader-valid train files | 884 |
| Loader-valid rows | 17,986 |
| Splits in loader rows | `train`: 17,986 |
| Invalid files | 0 |
| Loader text characters | 3,187,634 |
| **Loader tokens (frozen ByteBPE)** | **1,631,609** |
| Tokenizer SHA-256 | `f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad` |
| Loader scan time | 2,839.7 s (~47 min CPU) |

Exact command output for the loader count:

```text
elapsed_s 2839.7 rows 17986
loader_chars 3187634 loader_tokens 1631609 loader_tokens_M 1.632
```

Raw scan output before it was stopped:

```text
tokenizer_sha256 f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad files 1782
```

**Raw total tokens were not measured.** The tokenizer applies ~3,836 merge passes per byte
(`src/mentra/tokenization/bpe.py:82-86`); on 27 MB this is roughly 100 billion operations. The scan
ran ~2 hours (CPU 7,326 s) without finishing and was stopped. An approximate raw count was not
substituted, because the request specified an exact frozen-tokenizer count.

## Raw vs loader

The raw file set includes README files, metadata JSON, and cumulative snapshots.
`datasets/curricula/english/README.md:15-17` explicitly says not to combine folders because several
`academy_native_*` snapshots already contain earlier material. Line 76 says not to train unless the
owner explicitly authorizes that specific lesson. The loader-valid count is therefore the relevant
figure; the raw byte count describes what is on disk, not what a lesson may use.

## Suitability for 30–50M parameters

Measured: 1,631,609 loader tokens.

| Candidate size | Tokens per parameter |
|---|---:|
| 30,000,000 | 0.0544 |
| 50,000,000 | 0.0326 |

Equivalently, a 50M model would have about **31 parameters per available training token** before
holding out development data and removing cumulative duplicates. That is not a defensible size for a
first language-modeling run from this corpus alone.

**Correction:** I earlier said "roughly 3.6 tokens per parameter at 50M." That was wrong by two orders
of magnitude. The correct value is 0.0326 tokens per parameter, recorded above.

**Conclusion (inference from the measured count):** this corpus alone is not sufficient to justify
30–50M parameters. Additional authorized language data would be needed before that size is
reasonable. The decisive evidence is still a held-out language-modeling baseline on one lesson at the
accepted 4.5M shape; token count alone does not prove what the model can learn.

## T4 benchmark configuration (proposed, not run)

No T4 is available in this local session, so no GPU result is claimed. If an authorized T4 run is
made later, use a temporary copied checkpoint, never the accepted one:

- code: `src/mentra/training/language.py` through the canonical lesson path;
- shapes: accepted foundation (4,458,752 unique parameters) and, in a separate scratch candidate
  only, the predefined target shape (12,194,688 parameters);
- sequence lengths: 128, 256, 512; batch sizes: 1, 4, 8;
- steps: 20 warm-up + 50 measured, with optimizer state recorded;
- report tokens/second, peak VRAM, wall-clock per step, and final candidate digest.

This is a benchmark design only. No model-size commitment is made by this report.

## Gate status

Dataset suitability: **not sufficient for 30–50M parameters from the measured corpus alone**.
Next required evidence: read-only next-token loss and generation baseline on one staged lesson using
the accepted 4.5M-parameter shape. No training or promotion is authorized by this report.
