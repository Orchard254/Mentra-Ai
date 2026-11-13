# E107 labeled noun/verb generalization study

**Do not mistake the E107 result for E105 lineage or a qualified Academy model.** It uses three actual E106 surrogate source/word-recognizer checkpoints, kept frozen.

The two-column `labeled_words.csv` records 18 NOUN and 18 VERB examples (only 9+9 labeled for training per run); `external_words.csv` supplies 10+10 previously unseen-by-E106 word types for separate evaluation. Some isolated English words permit multiple grammatical roles; all scores measure assigned curated single-label use only.

## Run

```bash
python -m pytest -q e107/test_e107_word_pos.py
python e107/e107_word_pos.py --source-root e106/results --output output/e107 --steps 650
```

One run trains a 5,698-parameter POS head without updating any of the 63,181 parameters of its original learned E106 source and recognizer. Six heads and detailed reports are saved. The repeated probes are not a sealed confirmation exam.

**Latest five-line summary:** teaching recall 100%; previously recognized but POS-unlabeled word accuracy 55.6%; genuinely unseen source vocabulary 61.7%; random frozen-feature baseline 54.2% and 50.8%; nearest-labeled-word spelling baseline 58.3% and 67.5%. No generalized noun/verb skill is proven.

See `E107_REPORT.md` and `TASK.md` for caveats and the next experiment.