# E128 study contract and outcome

**Question:** Can randomized fact-specific interventions allow Mentra to infer *directed* source influence beyond passive source-report correlations, without giving it source copying labels?

**Predeclared local design:** Create a five-source simulation with randomized binary probe assignments independent of event truth; target delayed repeated reports; no hidden copy graph labels in optimizer, train 1,844 new weights only, freeze E127 ancestors, compare to fixed Bonferroni exact randomization, hold out unseen networks and three independent initializations. Positive model uses a supervised prediction target (heldout historic reports) but no edge classes. No causal relation may be inferred if the intervention is not isolated. Assess strict exact directed adjacency, directional FP/FN, lag accuracy, no-copy controls, shared external misinformation, source reliability drift.

**Additional post-hoc falsification:** After the main positive results, write a *different* generator with 45% intervention opportunities (versus 90%), random-walk reliability, longer shared misinformation bursts, copied followers of followers, and shared canary leakage. Use **previously saved frozen E128 checkpoints** with unchanged threshold; compare against exact statistical test, and preserve any failure. This challenge is a post-hoc same-author simulator and cannot be called preregistered or externally sealed.

**Main verdict:** Original in-simulator transfer works but differently generated evidence causes catastrophic false copying attribution, especially **44/270** complete no-copy networks correct with **633 false links**, whereas exact randomization familywise test is **270/270** with zero false links. Model not promoted.

**Important audits:** verify parent checkpoint SHA256s, optimizer updates only E128 new head, no copy edge labels in data or gradient, canary-bit permutation intervention-value ablation, unchanged `COPY`/E119–E127 regression tests, exact saved checkpoint byte reproducibility and clean ZIP archive integrity.

**No GitHub merges.** PR is draft stacked on E127 research PR #125. Hosted CI not verified due to owner-reported Actions credit exhaustion.