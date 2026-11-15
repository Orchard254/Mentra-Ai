# Original implicit-English alternatives for early-years Mentra lessons — v0.1.0

**12 author-created alternatives** to specific source TRAIN documents currently flagged for formal word-class instruction in original Academy data. Each alternative is an educational **proposal**, not approved training data, not an automatically merged replacement and not a KICD-certified curriculum design.

Source: Official KICD English Language Activities Grades 1–3 (Revised 2024) and official KICD lower-primary materials as **broad instructional guidance only**. No official KICD text is reproduced. Official navigation: https://kicd.ac.ke/cbc-materials/lower-primary/

## What was done
Each proposed passage provides a natural fictional situation, sentence examples, a short practice question with worked answer and a novel transfer-writing instruction. Passages do **not** introduce formal word-class labels such as noun, verb, pronoun or adjective, because the current editorial audit (PR #162) flagged inappropriate early-years terminology. The source original is still preserved **byte-for-byte** in merged Academy v0.5.0.

All 12 proposals include `replaces_original_id`, exact `replaces_original_sha256` from the current accepted canonical source, native stage, original school level metadata as available, and a clear `approved_for_training:false` gate. These are **candidate pedagogical alternatives**, not canonical `mentra.data.documents` rows; no tokenizer refitting or model training has been performed.

## Editorial boundaries
- **Do not silently replace** text or source hashes in `academy_native_v05/documents.jsonl`. Historical training and experiment provenance depends on the original records remaining immutable.
- A teacher or curriculum reviewer must first approve each alternative's content, level and objective. Some original sources lack certified official grade metadata, so any level tag remains provisional.
- If an approved replacement is needed later, version a *new* canonical dataset with clear original→replacement lineage and re-run split leakage and tokenizer diagnostics. Development/examination records must remain untouched.
- The selection covers 12 important teacher-led early-years examples, **not** all 53 review flags in PR #162. We have not claimed the remainder have been corrected.
- Explicit grammar terminology can still be considered at later educational levels, after qualified alignment review; don't erase research evidence.
- The current accepted V2 model, 4,096-ID frozen tokenizer, checkpoint ledger and Sol's experiment remain unchanged.

Sol's controlled feedback work in #167 is separate; do not automatically introduce these alternative examples to its preregistered arms, because that would confound the experiment.
