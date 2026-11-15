# First bounded target run (development only)

Command on source `e438871`:

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m mentra v2 train --corpus datasets/language/authored.jsonl --tokenizer output/v2/tokenizer.json --output output/v2/root --steps 20 --eval-every 20 --max-runtime 120
```

Exit 0. `root-run.json` is unedited output. The startup probe measured available
RAM, no CUDA, and target throughput before canonical initialization. Training
presented 2,560 labels across 20 optimizer steps. This is plumbing evidence only.
The tiny letters TRAIN document compresses to **five target tokens** under the
full BPE tokenizer: strong overfitting is expected. The large training loss drop
is not grammar learning. Public dev loss improved slightly (8.4506 → 8.3805),
remaining very high. No protected exam or official Academy mastery is claimed.

The first run exposed wasted work on padded rows (67.75 seconds versus the much
shorter synthetic probe estimate). The sampler now crops trailing all-PAD columns
without changing label quotas or document boundaries. Do not use the synthetic
probe rate as a promised end-to-end training rate. Frozen tokenizer/checkpoint
binaries stay outside Git; root hash/lineage metadata is recorded in later reports.
