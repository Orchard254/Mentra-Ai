# Mentra: B0 copying conditioning — forensic TRAIN-only diagnostic v0.1.0

This file is a **read-only diagnostic design**, not a lesson, a training augmentation, a new examination, or a basis for promoting weights. E-BLANK-001 (#178) was correctly rejected: 31/32 original TRAIN copies from demonstrations but 0/16 combined-shift unseen copies. The historical B0 TRAIN prompts used `Copy this text exactly: <text>\nAnswer:` and `Write only the supplied text: <text>\nAnswer:`. Heldout simultaneously changed the instruction, answer cue and supplied strings; the observed zero cannot isolate any one factor.

## Main factorial questions (single token/word-length class only)
This proposed diagnostic holds the copied text fixed across four pairwise-comparable prompt variants:

| Variant | Instruction | Response cue |
|---|---|---|
| V00 | Historical TRAIN: `Copy this text exactly:` | `Answer:` |
| V01 | Same instruction | New `Result:` |
| V10 | New author-written `Transcribe the written item unchanged:` | `Answer:` |
| V11 | New instruction | `Result:` |

The exact original heldout instruction strings and response label are **NOT reproduced**, and the original examination examples are not used as teaching or optimization targets.

**18 contents × 4 variants = 72 TRAIN-only diagnostic prompts**. Contents are: six precise B0 `copy-shown` TRAIN anchors (for which V00 is an exact existing TRAIN prompt); six new English words absent as exact replacement answers in PR #175's task bank; and six newly authored pronounceable synthetic strings similarly absent from that task bank. New-to-task-bank does not mean new to the tokenizer or earlier LM exposure.

### What each contrast tests (suggestive only)
- V00 historical anchor → sanity-check that the rejected demonstration checkpoint's previously memorized answers still respond in the same environment (also test accepted parent as negative control).
- V00 new text → asks whether a familiar instruction can transfer to a new text value.
- V01 versus V00 **for same text** → isolates the output cue change, without changing the instruction wording.
- V10 versus V00 **for same text** → isolates instruction wording change with cue held constant.
- V11 versus V00 → compound shift.
- Compare new common words versus new synthetic strings while holding wording/cue constant; verify each target's actual BPE token lengths before interpreting subgroups.

These are read-only TRAIN diagnostics **on a copied accepted parent or recorded rejected demonstrations child**, not new candidate training, checkpoint promotion, heldout success or architecture decisions. Record all raw continuations, EOS, token IDs, exact output, source/checkpoint/tokenizer hashes and input-token count. No post-hoc model selection, threshold tuning, reinjection of prompts into training, nor replacement of prior exam answers. The old E-BLANK protocol and results are immutable.

**Every row has `approved_for_training:false`, `approved_for_model_selection:false` and `approved_for_final_assessment:false`.** No scoring performed by the dataset author. A fresh preregistered experiment would need educator review and a *new* protected examination built independently. Avoid B1/B2/grammar until B0 transfer is established and previously accepted loss/behavior gates pass.

The purpose is to diagnose task-conditioning weaknesses, not to prove a new neural capability. Hidden variable confounds can remain, including tokenization length and prior language-model exposure.
