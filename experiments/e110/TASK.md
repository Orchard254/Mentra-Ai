# E110 bounded research task — input/instruction to output

**Hypothesis:** a neural controller trained with correct output strings can select a previously frozen computation branch based on an explicit instruction, and generalize to completely unseen word strings within known lengths.

**Development evaluation categories (documented after first trials):** trained commands × new real/nonce words; unseen compositions of taught command strings; never-taught synonyms; logical negation. A 95% exact-output target applies only to heldout *words paired with taught commands*, never to unrelated novel instructions. Baselines constant-copy, constant-reverse, hard-coded route and exact Python reverse.

**Constraints:** load actual E106 / E108 Stage-A / E109 source checkpoints, all parent parameters frozen, check fingerprints and 110 known-word recognition/POS probes and four reverse probes per seed, no old optimizer updates. Save only E110 controller as an isolated candidate. E105 and accepted Academy weights not available, so no stage promotion or false lifelong-learning claims.

**Required evidence:** three seeds, exact counts per condition including failures, full code, retained weights and saved checkpoint reload, local tests and archived provenance; full-repo CI status honestly recorded. Do not merge into `main` before independent review.