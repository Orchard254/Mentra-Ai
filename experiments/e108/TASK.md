# E108 research task — reverse E107's teaching sequence

Status: research-only executed negative result. Parent PR E106 #104 (surrogate); E107 #105 is a sibling rather than parent to avoid inherited POS training.

**Question:** Can 16 never-before-seen-but-labeled words teach noun/verb categories that transfer to already-seen but unlabeled words, and does transductive unlabeled consistency help without changing earlier weights?

**Protocol and acceptance:** freeze source+recognition parameters; exclude all E106 known words from labeled new-word teaching; only bare familiar words supplied to Stage-B optimizer; freeze Stage-A head before Stage B; record new and familiar holdouts, source fingerprints, same-known-word old predictions, before/after retained label competence, random-frozen and edit-distance controls. Full source, exact tests, and falsifying results required. Reject any adaptation that loses old label answers, misses unfamiliar generalization or does not outperform simple baselines. Research runs have no independent sealed qualification exam.

**Result:** thresholds for reliable generalization not met; adaptation failed. Keep draft, no merge/promotion. No full-repo CI due to GitHub Actions credit constraint.