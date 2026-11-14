# Mentra E111 — Failure-targeted missing-word exercise

**User objective (2026-11-14):** Teach Mentra to find the missing word using words it previously failed most often. Preserve its earlier weights.

**Interpreted scope:** Fill exactly one `[MASK]` in a short English sentence, choosing from 12 words previously misclassified as NOUN/VERB in E107/E108. The original E109/E110 errors are primarily reversal-letter and instruction-routing failures, not sufficiently repeated lexical meaning failures; use E107/E108 POS mistakes as the ranked source. The 12 chosen words each have >=6 observed original POS mistakes.

**Hypothesis:** New supervised contextual examples on recurrently failed words yield transfer to new sentence frames, without changing prior learned source/recognition/POS/reversal/instruction router. A successful model should improve on a 12-way random/constant guess AND a strong train-only TF-IDF classifier. Prerequisite phonological/contextual-semantic understanding has not been established.

**Task dataset:** Hand-authored exactly 96 train, 24 dev, 48 test sentence templates; one word masked, one exact target, six noun and six verb answer words. Tests have distinct entire sentence strings but may share context cues with train; no general unseen-vocabulary test. Teachers provide verified target words; no LLM external teacher or paid API.

**Execution:** Three existing E110 frozen checkpoint lineages (1301/1302/1303), restoring the actual E106/E108/E109/E110 weights and checking hashes. Freeze 76,705 previous parameters. Train only (A) new BiGRU/context head on previous frozen E106 word vectors; (B) TF-IDF lexical-only trained neural head; (C) lexical TF-IDF+frozen E106 fusion neural head. Compare simple nonneural TF-IDF logistic regression and chance. New head selection uses 24-case development scores, not heldout labels; the retrospective development process nonetheless saw the 48-case test and cannot claim sealed independence.

**Acceptance:** Old model hashes/predictions preserved exactly, actual gradient updates only in new layer, explicit train/dev/test and per-word errors, saved checkpoint reload, strict `torch.load(weights_only=True)`, no merge/promotion if new frame generalization fails to exceed comparator. Keep negative results intact.

**Verdict:** Earlier checkpoints preserved, 100% training recall, weak generalization, straightforward TF-IDF control stronger. Research draft only, DO NOT MERGE/PROMOTE.