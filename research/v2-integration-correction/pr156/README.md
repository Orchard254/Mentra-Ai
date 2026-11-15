# PR #156 — corrected published-head verification

Published commit tested: `568d0f0a69fde96d49c516e4090591b0eb7f1248`. Tree: `c9b04dbf80cf4efb2af43fe733beb467ccf954af`.
All commands in verification.json ran in the freshly cloned checkout, with no
PYTHONPATH override and no untracked source modules. Full outputs accompany this
record. Frozen checkpoint compatibility is read-only; logs contain hashes and
status only, no tensors or private backup contents. Source files are pinned in
verified-source-files.json. Follow-up evidence commits do not change those bytes.

Linux CPU, Python 3.12.14, Torch 2.15.0+cpu. Existing missing-NumPy warning remains;
native checks pass. Hosted GitHub Actions did not run (credits exhausted). Windows
is not claimed. No canonical weights/tokenizer, accepted pointer, V1/F1 code or
historical research records were changed. The integration supervisor owns merges.
