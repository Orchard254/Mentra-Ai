# E108: Never-seen labeled words → familiar unlabeled words

This is the user's reversed-sequence noun/verb teaching experiment, **not E105 or an accepted Mentra Academy continuation**.

Run after extracting the complete ZIP:

```bash
cd e108
python e108_novel_to_familiar.py --source-root ../e106/results --output results --teach-steps 600 --adapt-steps 200
python -m pytest test_e108_novel_to_familiar.py -q
```

- `novel_labeled_words.csv` is the ONLY noun/verb training-label source. All are absent from E106's seen vocabulary.
- `familiar_evaluation_only.csv` holds the evaluator's reference labels; Stage B only receives bare word strings and Stage A never receives this file's labels.
- New POS head is trained on 16 novel labeled spellings, then frozen; a separate adapter uses 24 unlabeled familiar spellings with pseudo-label/consistency updates, then frozen.
- 12 extra familiar words are held out even from unlabeled adaptation. Train word types, split seeds, per-item answers, and all hashes are stored in the run reports.
- Results and warnings: see `RESEARCH_REPORT.md` and `results/summary.json`. **Do not merge or promote.**