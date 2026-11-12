# MENTRA-002 / Issue #39 — G02.1 Licensed language foundations (task contract)

**Status:** DRAFT — awaiting owner decisions marked **[OWNER]**. No data may be
downloaded, committed or used before those approvals. Specification-stage work
only: no training, no teacher models, no paid compute.

**Gate:** G02 (product track), depends_on G01. G00 and G01 are **not passed**;
this contract authorizes specification and zero-cost local curation only. It does
not authorize merges to `main`, releases, or any claim of language capability.

**Program refs:** Issue #39 (MENTRA-002), program issue #46, gate G02 work item
G02.1 in [`agents/program.json`](../program.json): *"Manifest, source permissions
and contamination-safe train/diagnostic/val/test"*. Tracked here as the bounded
contract for that work item. G02.2 (evaluations) and G02.3 (training audit) are
out of scope.

## 1. Outcome

A legally usable, fully provenance-tracked, contamination-safe small text
foundation for the native byte-level student:

1. A **manifest** (`datasets/language/manifest.json`) listing every source:
   title, URL, retrieval date, license and license URL, SHA-256, byte count,
   split assignment, attribution text (if any).
2. **Four disjoint splits** as UTF-8 text files under `datasets/language/`:
   `train.txt`, `diagnostic.txt`, `val.txt`, `sealed_test.txt`.
3. A **contamination report** (`datasets/language/CONTAMINATION.md`): exact
   line-collision check (the same check `src/mentra/data/corpus.py` enforces)
   **plus** a token n-gram (e.g. 8-gram) overlap audit across every split pair,
   with near-duplicate sources quarantined or dropped. The current loader does
   *not* detect semantic near-duplicates; this audit is required before the
   manifest is accepted.
4. A **sealed-test protocol**: `sealed_test.txt` is never opened for training,
   tuning, checkpoint selection or diagnostics. Its SHA-256 is recorded in the
   manifest; only the hash is referenced until G02.2 preregisters evaluations.

## 2. Candidate sources (license review required before use)

| # | Source | License | Notes |
|---|---|---|---|
| A | Project Gutenberg texts in the US public domain (e.g. a small set of novels/essays) | Public domain (US) | Safest option; verify each title's status; keep attribution/manifest |
| B | Wikipedia dump, small filtered sample | CC BY-SA 4.0 | Requires attribution file and share-alike notice in redistribution |
| C | Project-authored original text (owner/project written) | Project-owned | Zero license risk; good for instruction-style probes |
| D | Open WebText / Common Crawl derivatives | Unclear/none | **Excluded** — provenance cannot be verified as licensed |
| E | Any proprietary LLM teacher output | External ToS | Excluded from this split; teachers only under G04 with independent verification |

**[OWNER] decisions required:**
1. Approve the source list (A/B/C subset) and the maximum total download size
   (proposal: ≤ 50 MB, CPU/local only, $0).
2. Approve whether the text files themselves may be committed to Git (proposal:
   yes only if total ≤ ~10 MB; larger sources stay manifest-only with a pinned
   re-fetch procedure and recorded hashes).
3. Approve CC BY-SA 4.0 redistribution terms for option B (attribution +
   share-alike), or drop B.

## 3. Split construction rules

- Splits are assigned **per source document**, never by random byte slicing, so
  documents never straddle splits.
- `train` : `diagnostic` : `val` : `sealed` ≈ 70 : 10 : 10 : 10 by bytes.
- No document, line, or 8-gram shingle may appear in two splits (verified; see §1.3).
- `diagnostic` is the only split adaptive/teacher diagnostics may ever see.
  `val` guides nothing unless preregistered in G02.2. `sealed` is untouched.
- The example fixtures in `datasets/examples/` remain smoke-test-only and are not
  part of the language foundation.

## 4. Pre-registered acceptance criteria (G02.1 only)

- [ ] Manifest validates: every file's SHA-256 matches; licenses recorded; URLs and retrieval dates present.
- [ ] Contamination report shows zero exact substantive-line collisions and zero cross-split 8-gram overlaps above threshold (threshold fixed before inspection, default: any shared 8-gram → quarantine).
- [ ] `mentra train` smoke run accepts `train.txt`/`val.txt` via existing `load_corpus` (no source changes expected).
- [ ] Sealed test SHA-256 recorded; sealed file not read by any committed tooling.
- [ ] `pytest -q` remains green; no new flat modules; data provenance documented.
- [ ] PR includes exact commands, environment, source SHA and the contamination report. Independent review required before merge.

**Explicit non-goals:** training runs, evaluation-suite authorship (G02.2),
checkpoint release (G02.3), any claim of language capability, any paid compute.

## 5. Failure behavior and negative results

- Ambiguous or encumbered license → source excluded; record exclusion and reason.
- Contamination found → offending documents quarantined; if irresolvable, restart split assignment; record in the report.
- If no sufficiently licensed corpus of adequate size can be assembled → G02 is
  blocked honestly; record the blocker; do **not** substitute unlicensed text.
- All exclusions and failures are recorded, not silently dropped.

## 6. Cost and rollback

- $0; local CPU; downloads ≤ 50 MB pending owner approval. No GPU, no API calls.
- Rollback: delete `datasets/language/` and revert this branch; no src changes.

## 7. Risks

- **License variability by jurisdiction** — mitigate by using US public-domain
  texts and explicit per-item license records; when in doubt, exclude.
- **Tiny-corpus overfitting** — accept and disclose; G02.3 must compare against
  scratch controls rather than claiming general language ability.
- **Contamination via near-duplicates** (retellings, editions) — n-gram audit and
  per-document split assignment; residual risk documented in the report.
- **Git bloat** — manifest-only for large sources; fixtures stay tiny.

## 8. Evidence required for the G02.1 PR

Commands run, outputs, source SHA, manifest, contamination report, split byte
counts and hashes, license notes, and an independent reviewer's sign-off. Hosted
CI is blocked (GitHub Actions credits exhausted); local trusted-runtime evidence
must be attached explicitly. Merge requires owner-supervised review; no unattended
merge while `main` is unprotected.
