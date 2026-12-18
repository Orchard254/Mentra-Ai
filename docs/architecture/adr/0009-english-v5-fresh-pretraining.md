# ADR — V5 fresh-weight pretraining

- Initialize a new Mentra foundation model from random weights; do not load the currently accepted checkpoint.
- Reuse only the standalone frozen 4,096-ID Mentra ByteBPE tokenizer fixture. A tokenizer is a text-to-ID mapping, not a neural-network weight checkpoint.
- Main V5 train split is optimization data; validation is development-only; test remains sealed. Worked-reasoning streams remain excluded.
- Store candidate artifacts under output/pretraining/english-v5/; do not modify the Academy ledger or accepted checkpoint.
- Rationale: the checkpoint dependency obscured the fresh initialization boundary. The current Python BPE fitter is too slow for fitting all 4,096 merges on this corpus in a practical Colab setup. Reusing the standalone fixture avoids that cost and removes any requirement to upload model weights.
