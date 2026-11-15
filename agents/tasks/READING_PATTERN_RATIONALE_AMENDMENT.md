# M001-R2 engineering refinement — temporary-note attention gate

This documents a bounded **post-initial-review implementation correction**, not a replacement for the originally precommitted R2 task and not a scientific preregistration claim.

The first locally tested R2 prototype compared **every original raw-sentence pair** directly (32 focused tests). That would not accurately implement the owner's two-pass reading concept.

The corrected implementation does the following:
1. **Pass 1:** retrieve already stored temporary note tokens produced at ingestion; a shared token is an **attention signal only**, not truth or semantic similarity.
2. **Pass 2:** investigate only attended pairs by reopening exact original source spans, applying the narrow programmed evidence grammar, and reporting an explicit tentative reason.
3. Do not automatically infer or merge facts. Pairs without overlapping temporary-note tokens may be **missed**, including real paraphrases. This is a known recall/discovery limitation, not hidden success.
4. Missing or malformed note JSON fails closed rather than silently omitting a possibly contradictory observation.
5. Re-run all previous focused tests, add attention-dependence tests, regenerate demonstration and update all evidence.

Local result after this correction: **34/34 focused isolated tests pass**. Cross-document demo retains 9 input observations but now produces **6** candidates (vs 9 before attention gating), with 1 contradiction, 1 same interpreted claim, 1 reversal, 2 shared relation+object, 1 lexical-only overlap. Source-based questions remain conflicting/insufficient appropriately. SHA256 files and Git blob hashes of committed Python/report/demo/test artifacts were reconciled to exact local tested bytes.

This makes R2 behavior align more closely with the proposed reading cycle, while still relying on programmed comparison, not neural learning. The accepted student weights were never opened or changed. Full installed-repo and independent review gates remain pending.
