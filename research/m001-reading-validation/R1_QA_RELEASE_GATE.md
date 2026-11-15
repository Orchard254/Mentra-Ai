# M001 reading integration — local safety QA and release blockers

Checked: 2026-11-15. Branch `feat/m001-r1-evidence-retrieval` stacked on PR #139.

## Executed in an isolated local Python 3.13 CPU runtime
```bash
cd /mnt/data/mentra_m001_r1_harden
PYTHONPATH=src pytest -q tests
PYTHONPATH=src python -m compileall -q src tests
```
Result: **23 passed**, exit 0, compileall success. Tests run on reconstructed subset from PR #139 and PR #140 memory sources with the documented security patches. They are not the complete installed public GitHub repository test suite.

Expanded regression cases:
- Questions/exclamations (including non-ASCII punctuation) cannot become source assertions.
- Thirty repeated questions cannot be converted into truth by frequency.
- A single conflicting source forces abstention even against five positive sources.
- Reimporting one source does not multiply evidence.
- Editing an observation after ingest fails closed at the query boundary.
- Editing a source passage invalidates its recorded SHA-256.
- Explicit `inspect-reading` performs source-hash/span checks using an exception, **not Python `assert`** (which disappears in optimized execution).

## Remote architecture inspection through GitHub
Fetched the live branch tree and `architecture/modules.json`:
- Exactly **16 domain registrations**.
- All 10 active domains have the required source filenames, `__init__.py`, and registered test modules. No unexpected flat source Python files.
- Original Transformer and byte-tokenizer Git blob SHAs match `main` **exactly**.
- Both new memory modules remain under the architecture's 400-line limit.

## Critical qualification boundaries
- **No** native neural weights were updated or retested; F1 accepted checkpoint remains unchanged and F2 stays unqualified.
- The read-side parser uses programmed grammar and deliberately abstains. A source asserting a statement does not prove world truth.
- SQLite source SHA-256 in the *same database* detects accidental/partial modifications but **is not an authenticated signature**; a malicious database editor could alter both the source and digest. Stronger integrity requires external trusted hashes or signed provenance.
- Only targeted local tests passed. Full repo `pytest -q`, native `mentra doctor`, installed CLI integration, complete package build and independent review **remain unexecuted**: the local container cannot resolve `github.com`.
- PR #139 GitHub Actions job #132732869342 failed in ~2 seconds with **zero executed steps**, so this is not a meaningful Python test failure. PR #140 targets the parent feature branch and has **zero check runs**.
- `main` GitHub branch is currently **unprotected**. Avoid claiming G00, release readiness, or verified CI.

## Integration disposition
**Keep PR #139 and stacked PR #140 open as drafts until real full-repository tests and an independent review are attached.** No automated merge, billing increase or cloud resource provisioning was performed. Once G00 checks become available, review parent PR #139 then rebase/retarget #140 onto `main`, complete the native CLI test suite, and merge only qualified changes.

Next implementation (on an isolated branch after release gates): typed source attribution and question-driven active recall with a measured learned candidate mechanism compared to the lexical baseline; never turn provisional overlap into an accepted neural relationship without independent evidence.
