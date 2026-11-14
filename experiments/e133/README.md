# E133 — Debug E132 before correcting it

This is an inspection and controlled follow-up on the genuine E132 toy neural checkpoints. All source, initial model weights, supplement sentences, negative results, and reproducibility files are included. It **does not modify** `main` or the official Academy student.

Run from the extracted E133 directory:

```bash
python -m pytest -q test_e133.py
python e133_debug_retrain.py                # rederive arms A/B from authentic E132 parents
python e133_direct_label_control.py         # post-hoc arm C (direct label supply)
python VERIFY_REPRO.py                      # clean-room reproduce all nine child checkpoints
```

Dependencies: Python 3.13, PyTorch 2.10, numpy, scikit-learn, pytest. No GPU needed. `REPORT.md` contains results and limitations. `VARIED_SENTENCES.txt` has 324 supplementary sentences for B. `DIRECT_LABEL_SENTENCES.txt` has 36 category-bearing passages used only in explicitly taught post-hoc arm C.

**Important:** A/B withhold goat, tractor and cactus category truth. C explicitly supplies it and is not an unseen-fact generalization experiment. All original E132 child and parent weights remain separate.