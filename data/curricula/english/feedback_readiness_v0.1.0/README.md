# Mentra — Level-aware error feedback (TRAIN-only candidate v0.1.0)

This **research dataset is not a new native text corpus and not trained weights**. Source case: accepted `V2/sentences-001` parent during ARTICLES-001 in #164; six TRAIN-only practice items emitted **empty string / EOS**. Thus the confirmed failure was **response not emitted**, not proven inability to distinguish articles. Do not infer grammar misunderstanding from silence.

## Contents
- `observed_train_feedback.jsonl`: **6 real observed TRAIN-only baseline failures**, verified against canonical original source IDs/text SHA-256; each contains unchanged prompt, expected authored answer, exact empty continuation, evidence record, and **three original assistant-authored explanation tiers**. The first tier teaches how to answer at all, second demonstrates contextual patterns **only after response readiness**, and third describes a more general rule **only after prior skill validation and educator approval**. These tiers are *proposed instructional content*, not confirmed effect.
- `original_response_readiness_train.jsonl`: **12 newly authored practice examples** for producing a single word or a short phrase. They are NOT model failures, not scored unseen exams, and not certified existing prerequisites.
- `validation.json`: source receipt and author-side checks.
- `tests/unit/test_level_aware_feedback_source.py`: assertions comparing data to the actual Git source record and canonical TRAIN source, without running the model or teaching.

## Critical boundaries
1. **TRAIN ONLY.** The 32 public ARTICLES-001 test prompts, their raw errors and every DEV/exam item are excluded from correction content. Do not use their scores to choose teaching samples or redefine success.
2. **Rejected candidate is NOT the parent.** The rejected candidate generated partial `Worked answer` headings, but those outputs are NOT mixed with baseline accepted-parent mistake evidence. Parent weights hash: `91d6e51c0d87726d3911235cf1f4694ab328301ba52c31cdc9adf52875d30835`; accepted checkpoint SHA: `deaa56a12deb93b4e2944a97d5174e74963ecdd9aa1751f76c09db978dbb4101`.
3. The confirmed response-readiness issue must be addressed first; after it is proven, study article/other rules separately. Some prompts ask for *one word*, others for *the entire phrase*; `The ruler` is a separate specificity/reference skill, and `an hour` requires an irregular sound-spelling fact. Do not conflate these tasks into a single naive grade-level grammar quiz.
4. Source skill `sentences` is a **neural stage**, not a confirmed school grade or mastery. KICD's lower-primary curriculum is only a *broad external educational reference*, and no KICD lessons or text were reproduced here. The project has not independently certified these teaching explanations.
5. These JSONL files are **annotation/training-design inputs**, NOT `mentra.data.documents` canonical lesson rows. They must NOT be concatenated into `academy_native_v05/documents.jsonl`, nor treated as proof of improvement. Sol must choose and preregister a specifically masked supervised objective, preserving the frozen tokenizer and existing accepted weights. Where explanations are included as input context, the learner's **correct answer**, not its prior error or teacher prose, must be the supervised response target.
6. A controlled study must compare equal-budget correction-only, level-aware explanatory feedback and unrelated learning from the same accepted parent, plus untouched parent baseline and honest held-out output/retention measures. Pass/fail thresholds determined **before** running tests; no examination-driven remedial retries. Track rehearsal costs.
7. No change to weights, code, accepted ledger or original source text is made in this PR.

Related handoff issues: [Colab/CUDA #166](https://github.com/Orchard254/Mentra-Ai/issues/166), [feedback experiment #167](https://github.com/Orchard254/Mentra-Ai/issues/167).
