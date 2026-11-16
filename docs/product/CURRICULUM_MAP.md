# Mentra Training Map — the lesson plan (2026-11-17)

**Status: binding arrangement for V2 preparation.** This file is the single
answer to "what does Mentra learn next, in what order, from what data, with
what gate". It replaces folder-driven improvisation. Authority:
[LEARNING_CONTRACT.md](LEARNING_CONTRACT.md) (binding stage order
F0 → F1 → F2 → F3 → F4 → K0 → K1 → K2), this document, and the owner.

**Owner decision (2026-11-17):** Mentra is still *in preparation*. No lesson
here authorizes or claims Academy graduation. KICD-aligned material comes
only after the foundation block passes.

## The binding rule that stops dataset piles

**No new dataset may be created without a lesson ID on this map, an owner
decision, and a preregistration.** The piles below exist precisely because
that rule was absent. Nothing already built is deleted by this document;
everything is *placed*, *quarantined* or *rejected* — visibly.

## The map

| # | Lesson | Contract stage | Dataset (measured 2026-11-17) | State | Gate to advance |
|---|---|---|---|---|---|
| 0 | F0 readiness diagnostic | F0 | verification harness; no teaching data | engineering evidence only | exists (PR #74); never promoted |
| 1 | Same or different? (RP-1) | **F1** | `datasets/curricula/mentra_reasoning_primitives_v01/` — train 3,999 SD / dev 401 / test_length 400 | **staged + verified; NOT trained** | ≥95% dev, ≥90% test_length, no F0 regression |
| 2 | Repeat-after-me (echo) | **F2** | `datasets/echo/teacher_repeat_v1.2.0/` (2885/160/16) — in-lesson exam 16/16 pass; **independent confirmation 0/24 → lesson NOT earned** | in-flight, unaccepted | own exam **and** independent sealed confirmation both pass |
| 2b | Copying drill | F2 | `datasets/curricula/english/academy_native_v12_copy_drill/` — 12,062 TRAIN items + 3,233 + 32 sealed transfer probes | **untracked, in flight** | same gate as lesson 2 after review |
| 3 | Find the match (RP-3→) | **F3** | reasoning block `matching` — 4,000 train / 400 dev / 400 test_length | staged; NOT trained | ≥95% dev, ≥90% test_length |
| 4 | Position in the line (RP-4) | **F3** | reasoning block `position` — 4,000/400/400 | staged; NOT trained | same |
| 5 | Count the items (RP-5) | **F3/F4** | reasoning block `quantity` — 4,000/400/400 (train is level-3 skewed) | staged; NOT trained | same **plus per-level ≥90%** |
| 6 | Sort the sequence (RP-6) | **F4** | reasoning block `ordering` — 4,000/400/400 | staged; NOT trained | ≥95% dev, ≥90% test_length |
| 7 | Who is oldest? (RP-7) | **F4** | reasoning block `relationships` — 4,000/400/400 | staged; NOT trained | ≥95% dev, ≥90% test_length |
| 8 | K0 alphabet | **K0** | `datasets/academy/k0/` (255/120/120 public dev, alphabet) + Academy English `letters` stage in v05/candidates (v05: 9 train + 1 dev; candidates carry 17/3) | present but **not assembled into a K0 lesson**; public validation only | preregistered ≥95% per skill family + sealed confirmation |
| 9 | K1 blending (m+a → ma) | **K1** | **MISSING — nothing exists.** Must be authored + verified before K1 | gap | novel combinations + F1–F4/K0 retention |
| 10 | K2 meanings and relations | **K2** | **MISSING** | gap | unseen entities + all prior retention |
| 11 | Sentences and connected thought | **P1/P2** | Academy English v05: `sentences` 91+9 dev; batch05 (12+4), batch06 (9+3) staged; `stories` 52+15, `paragraphs` 32+7 | present; pre-KICD | unseen combos + prior retention |
| 12 | KICD-aligned pathway | later stages | v05 family, batch04/05/06 staging, KICD audit + implicit-teaching proposals (`approved_for_training:false`) | **not started; owner-gated** | only after 1–10 pass |

## What the piles actually contain (and where they go)

| Pile | Reality (measured) | Disposition |
|---|---|---|
| `datasets/echo/letter_v0.1.0–0.4.0` | early teacher-led letter-echo diagnostics, 4 sealed probes each | **superseded by teacher_repeat**; quarantine |
| `datasets/echo/teacher_repeat_v0.5.0–v1.1.0` | untracked iterations of the answer-masked echo lesson | **superseded by v1.2.0**; quarantine after v1.2.0 decision |
| `datasets/numbers/echo_v0.1.0` | numbers-echo experiment; measured verdict **rejected**; probes corrected | **quarantine (rejected)**; keep evidence |
| `academy_native_v06_candidate` | validated union (284 records) | candidate — usable later, never direct training input |
| `academy_native_v07–v11_*` | preregistered answer-masked lesson candidates (interaction → copying) | staged candidates; v11/v12 copying are the live F2 line |
| `academy_native_v12_copy_drill`, `v13_selection_drill` | randomized drills, 13k / 20k items, untracked | **in-flight; owner/other-agent custody** — do not disturb |
| `implicit_teaching_alternatives_v0.1.0`, `editorial_kicd_alignment_2026-11-15` | KICD alignment audit + unapproved proposals | **not training data**; KICD-pathway inputs only |
| `datasets/academy/remediation/` | F-series V1 remediation, manifest-pinned | **archived V1** — historical reference; untouchable |
| `datasets/examples/`, `datasets/language/` | smoke fixtures / V2 dev corpus | infrastructure + development corpus — not curriculum |

## End-state folder shape this map implies (proposal, not executed)

- `datasets/curricula/` — only lesson packages on this map (current state is
  already this, verified by `datasets/curricula/README.md`).
- `datasets/experiments/` — the quarantine zone for echo/letter/numbers until
  each line is either graduated onto this map or formally retired (keeps
  evidence; stops "mechanically moved" losses).
- `datasets/README.md` — the two-zone index stays the only entry point.
- Nothing is deleted; V1 archive boundary preserved.

## Honest status of Mentra right now

Trained on one disposable fresh-root echo lesson (16/16 on its own exam,
**0/24 on the independent confirmation**) — i.e., **no Academy stage has been
earned yet**, reasoning block and English line are staged but untrained, and
the K1/K2 gaps above must be filled before any KICD material is legal to teach.

## Decisions requested from the owner

1. Approve this map as the binding lesson order (amend by owner direction only).
2. Create `datasets/experiments/` quarantine and move the echo/letter/numbers
   lines into it (moves only, no deletions, V1 archive untouched) — yes/no.
3. Next action: **train RP-1** (lesson 1) from the current development-accepted
   student, **or** author the missing **K1 blending** lesson first — your call.
