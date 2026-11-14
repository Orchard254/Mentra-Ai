# E127 experimental task contract

**Question:** Does E126 transfer to different temporal reporting processes? Can a new **copy-label-free** neural head adapt to delays, reliability shifts and common causes while older weights stay frozen?

1. **Before training E127**, evaluate real saved frozen E126/E125 checkpoints on an independently *implemented* generator with immediate/delayed copying, source quality drift, shared common shocks, joint stress, and no-copy-shock counterfactuals. Do not alter old weights.
2. Train a distinct new E127 temporal report-prediction head (1,756 parameters) from first 48 previously verified reports to later 32 previously verified reports. Do not read hidden group IDs/parents/true lag/current answer. No graph-supervision loss.
3. Freeze the new head. Evaluate with fixed `q_copy >= 0.50`, programmed connected components and gold groups used **solely to count held-out correctness**.
4. Compare frozen E126, frozen supervised E125, fixed Pearson baseline, independent-reporters baseline, and non-neural lag-based Bayes factor with a fixed cutoff. Evaluate post-hoc E127 threshold sensitivity separately, not as preregistered superiority.
5. Evaluate frozen E124's final confidence/abstention on separately verified development-selected thresholds, disclosing differences between grouping and utility.
6. Run a second post-training fixed-seed confirmation set without new training or tuning. Keep the same authored generator family caveat.
7. Check old checkpoint hashes/fingerprints, saved-head reload, real gradients, current-gold/source-label nonleakage, exact checkpoint retraining, inherited targeted regression suite, SHA256 archive manifest. Do NOT merge or qualify an official Academy model.

**Observed:** E126's grouping falls to 49/540 under delayed copying and 8/540 under common shocks. E127 improves to 352/540 and 128/540 respectively at its fixed 0.50 cutoff. The nonneural time-lag Bayes method achieves 484/540 and 252/540. The fresh post-training confirmation retains a similar ranking. There is no reliable causal-source discovery, and the frozen E124 final decision utility may be worse despite better inferred groups.

**Research classification:** Mechanistic synthetic negative/limited-positive result. Not externally blind; no raw-language source attribution; no evidence of solved catastrophic forgetting, new E105 accepted checkpoint, or better-than-classical production trust model.