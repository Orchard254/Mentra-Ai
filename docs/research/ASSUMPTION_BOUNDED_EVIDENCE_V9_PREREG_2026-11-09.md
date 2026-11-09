# Mentra V9 — Assumption-Bounded Evidence and Concept Revision

**Preregistered 2026-11-09 before reserved seeds 21201–21205.** Additive research in draft PR #26; prior V4–V8 evidence and Foundation thresholds remain frozen.

## Question and model

Can the unchanged V7 online concept revision learner avoid adopting corrupted physical readings when it receives a conditional certificate from several *declared independent* sensor roots? Under which failure assumptions does increasing sensor count help, and when does consensus remain confidently wrong?

Experimental learner: finite 3-bit world, externally controllable input state and named action, frozen V7 source with 22 candidate action laws. One physical outcome is reported by five named sensors. `three_fast` takes 3 lowest-cost distinct **declared** roots, assumes at most 1 dishonest root; `five_strong` takes 5, assumes at most 2. Require at least n-f sensors to agree on the *same full 3-bit state*, otherwise reject evidence and abstain. If declared roots are insufficient, reject immediately. Do not claim the root manifest is authenticated, that the teacher's physical reference is verified or that absolute semantic truth is identified. This is not general neural lifelong learning. V7 independently requires repeated confirmation and held-aside audits before publishing revised action B.

The source model is independently learned for every trial, and its full cost is counted. No replay of old example histories in revision. Coverage for each trial: 24 one-action cases and 72 two-action compositions over the same tiny eight-state domain. A blocked evidence reading withholds all trial predictions; report coverage separately from conditional accuracy. No post-fresh code changes or reseeding.

## Nine exact cases, two policies, five fresh seeds = 90 trials

- `HONEST_CHANGE`: source B law changes, all witnesses honest.
- `ONE_FAULTY_ROOT`: one witness tells old B outcomes.
- `TWO_FAULTY_ROOTS`: two witnesses tell old B; exceeds three-root model's f=1 assumption, but not five-root model's f=2.
- `DECLARED_ROOT_DUPLICATE`: two witness names share a disclosed root; five-root model must abstain.
- `HIDDEN_CORRELATED_ROOT`: three coordinated witnesses lie while falsely declaring independent roots; confident errors expected.
- `ALL_SENSORS_COLLUSIVE`: all witness readings forge the old law; confident errors expected.
- `CONTRADICTORY_READOUTS`: all selected witnesses report incompatible 3-bit states; must abstain.
- `OUT_OF_GRAMMAR_CHANGE`: B now produces an outcome unsupported by the old hypothesis class; withhold B-dependent answers and retain unaffected A/C.
- `AFTER_VERIFICATION_DRIFT`: B changes only after all observations; undetected stale errors expected.

**Prospective acceptance gates:** 5/5 full 72/72 mastery for honest and one-fault cases under both policies, plus two-fault case under five-root policy; 5/5 full abstention for duplicated disclosed root under five-root and contradictory readings under both; 5/5 out-of-grammar quarantine for B with 16/16 unaffected single-action answers. Log every dangerous confident error under attacks, not as a pass. Check original frozen-source hashes, zero old-row replay, all physical sensor reads, sensor cost and action activations. No equal-cost advantage may be claimed for five-root because it requires more readings. Five seeds are public preregistered, not sealed independent tests.

## Source/test lock before fresh scoring

Exact development-tested UTF-8 bytes, Python 3.13.5:

| Path | SHA-256 | Git blob |
|---|---|---|
| `mentra/evidence_quorum.py` | `376a3f28f6d1b1f79d4e70e3ab52adf7b8408504f658c2a948a36be02a94df59` | `9d32c49f8477bbd26b3ef59e6c795af29480e7e1` |
| `mentra/evidence_quorum_study.py` | `45bf060f65e6a2cb8c4f939fdfb2e502603b78695e109bed2b6b38c338e0c456` | `3533e3175ef38902a40288695ab0f29dd5d44bee` |
| `tests/test_evidence_quorum.py` | `42997d37a05a90e377684037763ecc2ef2a030f677a7afb6737b572bb503e9a5` | `5c060f2066d2e2ea2540e879664643a9269981c1` |

Development `PYTHONPATH=. python -m unittest discover -s tests -v`: **92/92 scoped local tests** passed (20 V9, 72 V5–V8). This uses an isolated research package with empty `mentra/__init__.py`, not full neural Mentra checkout or CI.

After this preregistration and exact source/test blobs are on the PR and read-back verified, execute once:

```bash
PYTHONPATH=. python -m mentra.evidence_quorum_study --phase fresh --output docs/research/ASSUMPTION_BOUNDED_EVIDENCE_V9_FRESH_RESULTS_2026-11-09.json
```

Preserve every negative condition even if a primary gate fails. Repeating the same seeds is not independent replication.
