# English Pretraining Corpus V6.0

Local archive: `english_pretraining_corpus_v6.zip` (not committed; `*.zip` is gitignored).
Pinned SHA-256: `32603d6c445d7d982e905bd344c35ca8e074c6bcd85f729038aa1a31642bb5ae`.

V6.0 supersedes V5.0 and is a superset of it: it keeps the complete V5 English text
corpus, the worked-reasoning auxiliary stream and the optional Wikimedia source
pipeline, and adds 2,502 KICD/KEC curriculum documents to the **train split only**
(validation and test are untouched), plus the project's chat/SFT datasets, their
generators, and evaluation/training tools.

## Main text corpus

| Split | Documents | Notes |
|---|---:|---|
| train (`train.jsonl`) | 2,704 | 202 original synthetic + 2,502 appended KICD/KEC |
| validation (`validation.jsonl`) | 26 | mapped to Mentra `development` |
| test (`test.jsonl`) | 20 | mapped to `sealed`; never used for optimization or development evaluation |

Total: 2,750 documents, 405,571 words (main corpus). The worked-reasoning auxiliary
stream stays excluded, as in the V5 run.

94 of the appended documents are genuinely Kiswahili KICD material
(`metadata.language = "sw"`; 93 `kicd_design`, 1 `kec_lms_transcript`). The V6 importer
keeps them with their real language tag instead of silently dropping owner-supplied
data. Filter on `language == "en"` downstream if an English-only stream is required.

## Integrity

`SHA256SUMS.txt` inside the package covers all 46 `.jsonl`/`.txt` data files and was
verified with zero mismatches. The importer additionally pins the archive SHA-256 and
checks the manifest version, document count, split labels, record schema, content
hashes, duplicate text and split counts.

## Training policy

- **Language scope**: English-only by default (`--languages en`). The 94 Kiswahili
  documents stay in the archive with their real tags; `--languages all` trains on
  every language.
- **Development set**: 10% of the curriculum train documents are held out as
  development (`--curriculum-development-fraction`, deterministic, source-group
  disjoint; chapters of one book move together). Early stopping therefore measures
  the added curriculum material instead of only the older synthetic development set.
  The sealed split is never touched.
- **Rights**: every imported record keeps its source metadata (`origin`,
  `source_path`, `grade`, `sha256`) and carries an owner-authorized,
  internal-use-only consent receipt. No redistribution is implied.

## Run

    python scripts/pretrain_english_v5.py --dry-run --device cuda
    python scripts/pretrain_english_v5.py --device cuda --steps 10000 --eval-every 50 --batch-size 1 --sequence-length 512

The script auto-detects the corpus version from the archive manifest; `--archive`
selects a different ZIP (for example the V5 archive), and `--output` overrides the
default `output/pretraining/english-v6-adaptive/`. Outputs are candidate-only.
