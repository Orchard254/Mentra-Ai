# ADR 0009 — Academy lessons and task-gated same-student experiments

2026-11-15, owner-directed Academy integration. No model shape, tokenizer,
autoregressive objective, optimizer defaults or accepted binary changes. Original
V1/F1 evidence stays immutable. The native loss-based continuation remains a
prerequisite; Academy promotion additionally requires preregistered measured task
improvement and controls. Source stages remain coarse exposure metadata, not
KICD grade certification or proof of previous grammatical mastery.

Implement in existing domains: data/academy.py selects unique canonical TRAIN
sources and extracts authored practice Q/A fields; curriculum/academy.py binds
stage/lesson/source IDs, parent/tokenizer/probe digests, budget and acceptance;
evaluation/academy.py records raw native responses and contrasts authored choices;
training/academy_language.py coordinates two same-parent arms and retention;
interfaces/academy.py provides explicit V2 CLI operations. Register every file;
keep files below 400 lines. No new top-level package or remote teacher dependency.

Only canonical lesson documents teach the model. Metadata, DEV, examination items,
answer indexes and evaluation gold never become training input. Parsing an authored
answer for evaluation is not a grammatical inference engine. Decoding remains the
native model's unedited tokens; graders compare its response to fixed references.
The article diagnostic uses first-answer accuracy because following a teacher
answer with another lesson line is not itself a wrong article choice; full-response
exactness is also reported and no broad grammaticality claim follows from a match.
Contrastive scores use model logP(space + candidate + newline | prompt), not rules.

Preregister before scoring/updating: corpus and probe hashes, explicit teaching vs
unrelated control IDs, parent hash, seed/schedule, 15% rehearsal and thresholds.
Compare unchanged parent and equal-step/token unrelated teaching, both native arms
forked from the same accepted weights. No new scratch student or parameter reset.
Only the candidate arm may be considered for acceptance, after all native loss and
per-stage retention checks AND measured task gates pass. V2/Academy/ lesson IDs
fail closed without an Academy qualification record; generic candidate review
cannot silently promote one on loss alone. Public diagnostic results are not a
sealed independent confirmation or scientific efficiency claim.

Corrective teaching requires a separate explicit correction-mode plan and verified
TRAIN-practice feedback from the current accepted weights. Only preregistered,
author-reviewed closed-answer practice IDs are eligible; answers must match the
canonical TRAIN text/hash. Reuse the corresponding original documents, not a
second answer-index copy. Do not use DEV/exam errors to select corrective text.
Current corrective focus is excluded from old-source rehearsal so the 15% quota
remains transparent. Rollback retains the last accepted student and all rejected
candidates; a failed candidate is never silently made the parent. A new corrective
attempt needs a new plan/probe contract, not post-hoc threshold adjustment.

One bounded, single-seed pilot can fail. Preserve raw outcomes and explain limits:
frozen tiny-fit BPE chunks, limited educational exposure, small public tasks,
reference-grading ambiguity and previous loss-only skill acceptance. No paragraph,
F1/F2/K0, lifelong-learning or efficiency certification is implied. Supervisor owns
merge/review; no hosted CI pass is claimed while credits are exhausted.
