# Mentra Training Map â€” the lesson plan (2026-11-17)

**Status (2026-11-17, corrected): this map is a DEVELOPMENT arrangement, not an
officially accredited Academy progression.** It is the single answer to "what
does Mentra learn next, in what order, from what data, with what gate" for the
V2 development track â€” but read it against the official record before treating
any lesson here as earned. Authority: [LEARNING_CONTRACT.md](LEARNING_CONTRACT.md)
and [agents/tasks/NEXT.md](../../agents/tasks/NEXT.md).

**Owner decision (2026-11-17):** Mentra is still *in preparation*. No lesson
here authorizes or claims Academy graduation. KICD-aligned material comes
only after the foundation block passes.

## Official record (verified 2026-11-17 against agents/tasks/NEXT.md and research/f2-qualification/REPORT.md)

- **F0** readiness diagnostic â€” complete (engineering evidence only, PR #74); never promotes.
- **F1 input-dependent learning â€” OFFICIALLY ACCEPTED** (archived V1 track; issue #80 / PR #79; `F1/CODE-20261112`, digest `26dfe6a9â€¦`). V1 is archived; this acceptance stays pinned and cannot be extended or converted into a V2 foundation.
- **F2 copying â€” EXECUTED 2026-11-12, NOT QUALIFIED** (issue #82 / PR #83, open): all 3 replay arms pass F1-retention (1.0000/1120) and termination but fail the preregistered `length:5 â‰¥ 0.95` bar (.9325 / .9250 / .8825); 0 of 3 seeds pass; F1 collapses to 0/1120 without 12.5% replay. **No frozen F2 confirmation may be opened on this evidence; any reworked F2 attempt requires a newly preregistered amendment or design review before training; the 0.95 bar and that examination may never be weakened or re-used.**
- **F3, F4, K0, K1, K2 â€” never run.** Blocked behind F2.
- **V2 development track (active):** a separately retrained V2 lineage consumed interaction â†’ identity â†’ copying development lessons; `accepted_development` only (scope: "development continuation only; not V1/F2/K0 or sentence mastery"), review = owner-authorized self-review, and public-development loss **degraded** across the accepted sequence (letters 7.459â†’7.543, sentences 7.470â†’7.580, tolerance `max_loss_increase 0.25`). **It is not a curriculum credential and no official lesson has been earned on V2.**
- The verified-accepted V2 checkpoint exists only as a development continuation point; the official continuing-student lineage required by the contract does not yet exist on V2.

## Consequences for this map

- Nothing in the table below may be labelled a completed or passed Academy
  lesson. All gates listed are **development** gates until an owner-authorized,
  preregistered foundation qualification runs on the continuing V2 student.
- The reasoning block is staged, verified data â€” it is not an official F1
  qualification (the V2 lineage has not passed one).
- F2 as a *contract stage* is blocked pending a new preregistered amendment; the
  V2 echo/copy development lines here are experiments toward such an amendment,
  not F2.



## The binding rule that stops dataset piles

**No new dataset may be created without a lesson ID on this map, an owner
decision, and a preregistration.** The piles below exist precisely because
that rule was absent. Nothing already built is deleted by this document;
everything is *placed*, *quarantined* or *rejected* â€” visibly.

## The map

| # | Lesson | Contract stage | Dataset (measured 2026-11-17) | State | Gate to advance |
|---|---|---|---|---|---|
| 0 | F0 readiness diagnostic | F0 | verification harness; no teaching data | engineering evidence only | exists (PR #74); never promoted |
| 1 | Same or different? (Foundation slice) | **F1 candidate** | `datasets/curricula/Foundation/` — 3,891 TRAIN / 381 public DEVELOPMENT | prepared; NOT trained | independently withheld input combinations, constant-response control, and termination |
| 2 | Repeat-after-me (echo) | **F2** | teacher-repeat lineage was deleted on 2026-11-17 at owner direction; content remains recoverable from git history (commits `fc59caa`, `f6fc195`, `f8ff3c4`, `216875c`) and from the owner's local backup â€” nothing was learned from it | deleted per owner; regeneration requires rerunning the build pipeline | new preregistered amendment, then run fresh |
| 2b | Copying drill | F2 | `datasets/curricula/english/academy_native_v12_copy_drill/` â€” 12,062 TRAIN items + 32 sealed transfer probes | **untracked, in flight** | same gate as lesson 2 after review |
| 3 | Find the match (Foundation source slice) | **F3** | `datasets/curricula/Foundation/` — matching: 4,000 TRAIN / 400 public DEVELOPMENT | prepared source pool; NOT trained | lesson-specific preregistration + isolated sealed exam + retention |
| 4 | Position in the line (Foundation source slice) | **F3** | `datasets/curricula/Foundation/` — position: 4,000 / 400 | prepared source pool; NOT trained | lesson-specific preregistration + isolated sealed exam + retention |
| 5 | Count the items (Foundation source slice) | **F3** | `datasets/curricula/Foundation/` — quantity: 4,000 / 400; level-3 skew remains | prepared source pool; NOT trained | per-level thresholds + isolated sealed exam + retention |
| 6 | Sort the sequence (Foundation source slice) | **F3 candidate** | `datasets/curricula/Foundation/` — ordering: 4,000 / 400 | prepared source pool; NOT trained | lesson-specific design must establish whether it qualifies as F3 or F4 |
| 7 | Who is oldest? (Foundation source slice) | **F3** | `datasets/curricula/Foundation/` — relationships: 4,000 / 400 | prepared source pool; NOT trained | lesson-specific preregistration + isolated sealed exam + retention |
| 8 | K0 alphabet | **K0** | `datasets/curricula/k0/` (255/120/120 public dev, alphabet) + Academy English `letters` stage in `pp1_g3_mixed_english_source_v0.5.0`/candidates (v0.5.0: 9 train + 1 dev; candidates carry 17/3) | present but **not assembled into a K0 lesson**; public validation only | preregistered â‰¥95% per skill family + sealed confirmation |
| 9 | K1 blending (m+a â†’ ma) | **K1** | **MISSING â€” nothing exists.** Must be authored + verified before K1 | gap | novel combinations + F1â€“F4/K0 retention |
| 10 | K2 meanings and relations | **K2** | **MISSING** | gap | unseen entities + all prior retention |
| 11 | Sentences and connected thought | **P1/P2** | Academy English v0.5.0 mixed source: `sentences` 91+9 dev; G1–G3 contextual reading (12+4), G1–G3 grounded narrative reading (9+3) staged; `stories` 52+15, `paragraphs` 32+7 | present; pre-KICD | unseen combos + prior retention |
| 12 | KICD-aligned pathway | later stages | v0.5.0 mixed source family, PP1/PP2 foundational literacy plus G1–G3 reading staging, KICD audit + unapproved implicit-teaching proposals (`approved_for_training:false`) | **not started; owner-gated** | only after 1â€“10 pass |

## What the piles actually contain (and where they go)

| Pile | Reality (measured) | Disposition |
|---|---|---|
| `datasets/echo/` (all versions) | early letter/teacher-repeat lineages, 26 units, untracked iterations | **DELETED 2026-11-17 at owner direction; regenerable via the build pipeline; recoverable from git history (`fc59caa`â€¦`216875c`)** |
| `datasets/numbers/echo_v0.1.0` | numbers-echo experiment; measured verdict **rejected** | **DELETED 2026-11-17 at owner direction; recoverable via git + `build_numbers_echo_dataset.py`; rejection verdict recorded in git history** |
| `pp1_g3_cumulative_snapshot_v0.6.0_candidate` | validated union (284 records) | candidate â€” usable later, never direct training input |
| `pp1_g3_*_snapshot_v0.7.0_candidate` â€¦ `pp1_g3_copying_snapshot_v0.11.0_candidate` | preregistered answer-masked lesson candidates (interaction â†’ copying) | staged candidates; the v0.11/v12 copying candidates are the live F2 line |
| `academy_native_v12_copy_drill`, `v13_selection_drill` | randomized drills, 13k / 20k items, untracked | **in-flight; owner/other-agent custody** â€” do not disturb |
| `unapproved_implicit_teaching_alternatives_v0.1.0`, `kicd_alignment_editorial_2026-11-15` | KICD alignment audit + unapproved proposals | **not training data**; KICD-pathway inputs only |
| `datasets/academy/remediation/` | F-series V1 remediation, manifest-pinned | **archived V1** â€” historical reference; untouchable |
| `datasets/examples/`, `datasets/language/` | smoke fixtures / V2 dev corpus | infrastructure + development corpus â€” not curriculum |

## End-state folder shape (decided and executed 2026-11-17)

- `datasets/` contains only: `curricula/` (all lesson packages on this map),
  `examples/` (smoke fixtures), `language/` (V2 dev corpus), `README.md`
  (two-zone index) and `academy/remediation/` (V1 archive, pinned).
- `datasets/echo/` and `datasets/numbers/` were deleted at owner direction;
  every deleted unit is recoverable from git history.
- `datasets/curricula/k0/` holds the K0 alphabet exercises (moved with history
  from `datasets/academy/k0/`).
- Nothing was lost that git did not record; the deletions are committed.

## Honest status of Mentra right now

**No Academy stage is earned anywhere in the active track.** Officially, the
archived V1 lineage reached F1 (accepted); F2 failed at development and blocks
everything after it. The V2 development lineage has only
`accepted_development` continuation evidence (with degraded public-development
loss and a self-review, not an independent confirmation). The numbers-echo
experiment was rejected; the teacher-repeat lesson passed only its own exam.
The reasoning block and the English line are staged but untrained, and the
K1/K2 gaps above must be filled before any KICD material is legal to teach.

## Decisions requested from the owner

1. **Product decision:** authorize a **V2 foundation qualification** (a
   preregistered F1-equivalent for the continuing V2 lineage, e.g. Route the
   same CODE-style protocol or an owner-designed equivalent, on the current
   development-accepted student or a fresh V2 foundation root) â€” or keep V2
   explicitly in development-only mode with no official Academy progression.
   Without one of these, "we start teaching" cannot be said truthfully.
2. Confirm whether to remove the two remaining kept dependencies:
   `datasets/language/` (29-document V2 tokenizer corpus â€” deleting breaks the
   V2 CLI docs and four tests) and `datasets/examples/` (quickstart smoke
   fixture). Until you confirm, both stay.
3. Next concrete step: preregister the V2 foundation qualification
   (examination, seeds, controls, retention bars) **before** any training run.
   No training starts before that preregistration exists and you approve it.
