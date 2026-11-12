# F1 acceptance — first official student checkpoint (issue #80)

Date: 2026-11-12. Base: `main` @ `9760cbb` (PR #79 merged). Branch:
`feat/f1-accepted-lineage`. Owner decision:
[GitHub issue #80](https://github.com/Orchard254/Mentra-Ai/issues/80)
(Orchard254, 2026-11-12): **APPROVED FOR OFFICIAL F1 CHECKPOINT ACCEPTANCE**,
canonical student = N1/F1 `CODE <operand>=` candidate seed **20261112**.

Scope: one bounded synthetic F1/CODE rule. Not F2, K0, Academy graduation,
or a proof of general or continual learning.

## What was done

1. **Original candidate re-verified** (read-only) against issue #80's pinned
   digests — `research/f1-acceptance/accept.py` exits 2 unless every pin
   matches: file `1b009e21b42a00fb7621ecef0ead8d73cfa0ca942381b9d220e48c1d84b95ec9`,
   initial weights `be5a2498…`, selected/final weights `ee76ca7a…`, strict
   schema, preregistered config (`context 32, d_model 64, 4 heads, 2 layers,
   vocab 256, dropout 0.0`), `officially_accepted: false`, `parent_sha256:
   null`. The official lineage verifier also passes
   (`lineage_check.py` → **108/108**, exit 0).
2. **Accepted artifact created** through the same strict serializer
   (`atomic_torch_save`): identical weights, optimizer state and step; only
   `foundation` acceptance metadata changed (`officially_accepted: true`,
   accepted lesson id `F1/CODE`, decision `first_accepted_student`,
   explicit owner approval reference, `parent=null`, empty prior accepted
   inventory, evidence digests). Accepted file:
   `output/accepted/f1-code-seed-20261112.pt` (outside Git), digest
   **`26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623`**.
   **Weight fingerprint unchanged**: `ee76ca7a…` (verified after reload).
   The original candidate was then set read-only and is preserved
   byte-identical at `output/f1-qualification/candidate-seed-20261112.pt`.

   **Rebuilt once after independent review, before merge.** The first
   artifact (digest `22b8b27e5eced0096b8a25975aeb156684ac04ea8438f141be960d5fac548022`,
   same weights) embedded evidence digests computed on CRLF working-tree
   bytes, which do not match the committed LF blobs — the manifest failed
   its own audit from a fresh clone. `accept.py` now defines text-evidence
   digests as SHA-256 of the CRLF→LF normalized file (identical to the
   committed LF blobs, verified), and `--verify` fails closed when the
   embedded evidence digests do not match the recomputed ones (this closes
   the verifier's D1/D2 findings). The superseded artifact was deleted
   before merge; the rebuilt artifact's digest is the one pinned
   everywhere. Weights were never retrained, reselected or changed in
   either build.
3. **Independent reload verification** of the accepted artifact: strict
   load, config equality, weight fingerprint equality, acceptance flag,
   step (1200) and `best_val_loss` preservation (0.0004419214965309948,
   measured at selection), embedded evidence digests recomputed and matched
   (development `35062ad7…`, frozen confirmation `baaef9aa…`, confirmation
   `14298223…`, protocol `703567cf…` — all SHA-256 of the CRLF→LF
   normalized committed bytes) — through `accept.py --verify`, exit 0.
4. **Manifest** (hash-only, no weights):
   `research/f1-acceptance/acceptance-manifest.json`, schema
   `mentra-accepted-checkpoints/1`, stored LF-normalized. **Committed file
   digest (LF) `cce622e1fe5f5e421c84e6dc0524e986776099e9f9fc6d908b06861653db1054`**
   — the activation tool writes LF and reports this value, so worktree and
   committed blob agree exactly. (An intermediate record cited `8c5c938f…`,
   the CRLF worktree hash of the same JSON; corrected.) Backup/restore
   method is recorded in the manifest. Students' weights are never
   committed to Git.
5. **Continuation hardened** (issue #80, item 4): `train_stage(parent=…)`
   now requires the parent to be listed in the committed registry with the
   exact file digest, to record `officially_accepted: true`, to match the
   registry weight fingerprint and configuration, and to present matching
   lineage; anything else fails closed before any optimizer step. Negative
   tests prove: unlisted well-formed parent rejected; listed but
   unaccepted parent rejected; fingerprint or configuration mismatch
   rejected; missing registry fails closed; live object rejected; failed
   child leaves parent byte-identical. The **bare development candidate is
   rejected** by the committed default registry (verified in-process and
   pinned by tests).
6. **Confirmation scorer hardened** (issue #80, item 5): the frozen
   confirmation predicate now fails closed unless the scored candidate is
   byte-identical to the development candidate; truth-table test pins the
   rule. (The recorded F1 confirmation stays valid: every arm matched.
   Future confirmation runs re-freeze a protocol that includes this rule.)

## Verification transcripts (this machine, 2026-11-12)

| command | exit | result |
|---|---|---|
| `python research/f1-qualification/lineage_check.py output/f1-qualification research/f1-qualification/evidence/results.json` | 0 | `passed: true`, 108/108 |
| `python research/f1-acceptance/accept.py` | 0 | activation summary (weights unchanged, accepted digest `26dfe6a9…`) |
| `python research/f1-acceptance/accept.py --verify` | 0 | all checks pass incl. embedded-evidence + manifest consistency (`manifest_sha256` `cce622e1…`, equals committed LF blob) |
| in-process: `verified_accepted_parent(<accepted>, …)` with default registry | 0 | accepted; entry `F1/CODE-20261112`, `parent None` |
| in-process: `verified_accepted_parent(<original dev candidate>, …)` | 0 | `ValueError: not listed in the accepted checkpoint registry` |
| `python -m pytest -q` | 0 | **129 passed** (incl. 18 new acceptance/confirmation tests) |
| `mentra doctor` | 0 | `"status": "pass"` |
| `python -m ruff check <changed files>` | 0 | all checks passed |

## Lineage (immutable)

`parent = null` → F1/CODE accepted student `F1/CODE-20261112` (accepted
`26dfe6a9…`, weights `ee76ca7a…`, initial `be5a2498…`). Development and
frozen-confirmation evidence are each committed and LF-digest-pinned; the F1
examination seeds are burned by design (single-use). The next stage
(F2) can only continue from this root through the accepted registry.
