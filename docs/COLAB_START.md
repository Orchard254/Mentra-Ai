# Google Colab first steps for Mentra

Start here: [notebook](../notebooks/Mentra_Colab_Native_Training.ipynb).

## What you need

- A free Google account and access to [Google Colab](https://colab.research.google.com/).
- Permission to download the **private** `Orchard254/Mentra-Ai` repository as a ZIP in GitHub. Under **Code → Download ZIP**, obtain `main`; upload this ZIP in the notebook. **Never type a GitHub token in the notebook.**
- Colab CPU or (if available at no charge) GPU. A GPU is not necessary for a setup smoke test.
- No paid cloud project, external LLM API key, pretrained model or subscription is required.

## What runs

The notebook validates the original native `MentraLM` source, starts **two models from one identical random initialization**, trains a fixed-curriculum and an adaptive error-category curriculum on independently verified elementary addition, and reports pair-disjoint validation and final-test accuracy. It saves both PyTorch neural checkpoints and JSON measurements. Only Python is the answer oracle. This is a **development diagnostic**: it is not a full general-purpose AI model, meaningful broad reasoning, teacher-LLM distillation, or demonstrated data efficiency.

Both arms have the same student optimizer-step and example-presentation budget; actual token counts and diagnostic evaluation costs are separately recorded. The adaptive curriculum selects lessons using its diagnostic set, **never the val/test set**, and neither arm opens final test cases until checkpoint selection. Symmetric addition pairs are kept in the same split to avoid reverse-pair leakage. If either method fails, **keep the negative result**.

## Save work; avoid unexpected charges

Colab sessions expire, so run the final notebook cell to **download the ZIP of checkpoints and reports**. No private source code is uploaded to third-party AI services. Using the notebook with the free tier does not itself rent Google Cloud virtual machines; GPU access may be limited or unavailable. **Do not enable paid Colab or Google Cloud billing** for this pilot. A 30–80-step CPU smoke test is enough to confirm wiring; larger runs should be selected consciously after checking the first report.

The project repository is private; a `git clone` without GitHub authentication generally fails, so the notebook uses **manual GitHub ZIP upload** rather than exposing secrets. The notebook does not push checkpoints to GitHub. When using a licensed teacher model later, verify outputs and count its generation costs separately.

## Run locally without Colab

From the Mentra repository root, with PyTorch >= 2.2:

```bash
python -m unittest discover -s tests -p 'test_colab_arithmetic_pilot.py' -v
python -m scripts.colab_arithmetic_pilot --device cpu --steps 80 --batch-size 16 --eval-every 20 --output-dir output/colab_arithmetic_pilot
```

## Next go/no-go gate

Reproduce the run with more seeds on a **fixed protocol**; compare total examples, tokens, compute and held-out accuracy between adaptive and fixed curricula. If the adaptive method reliably improves across unexplored cases, extend the student teaching sequence to quantities, multi-digit addition and carry, and only then investigate optional LLM-generated validated lessons. The independently trained student must run without a teacher.
