# Bounded teacher-directed interaction lesson

**Status:** lesson design contract; not trained, evaluated, or Academy-certified
**Purpose:** prepare one bounded V2 continuation lesson for the existing accepted
student. This document does not authorize a new student lineage, replace Academy
prerequisites, or change the general mastery/retention rules in the
[learning contract](LEARNING_CONTRACT.md).

## Learning objective

Given a dialogue ending in a teacher turn that explicitly identifies one target
for the current student turn, Mentra emits **only that target**, exactly, and
terminates its turn. The behavior is operational, not a claim that the model
understands human intentions or recognizes a teacher as a person.

The target-selection task must require the latest instruction and the teacher's
emphasis cue. It must not reduce to copying the last token, a fixed field, or a
single memorized phrase. Some examples therefore include a previously mentioned
decoy, a prior successful student turn, or an explicitly contrasted target, with
the intended output determined by the current teacher instruction.

The student's role is to answer. It is **not** trained to produce teacher praise,
grade itself, or decide whether a previous answer was correct. The teacher's
feedback is part of the supplied dialogue history only when its content is
supported by the recorded prior response and deterministic verifier.

## Beginner assumption and lesson placement

Treat the student's language ability as **unknown until measured**. A tokenizer
that can encode a character or word does not show that the student can recognize,
copy, interpret, or use it. Do not infer language knowledge from the architecture,
training loss, or a disposable model's behavior.

Before this lesson, run a bounded baseline on the exact accepted checkpoint:
generation and termination; identity-preserving responses to short known and
unseen sequences; and whether the response changes appropriately when the
instruction or target changes. These are diagnostics, not teaching data or
mastery claims. Use the observed error categories to select the smallest
prerequisite lesson already allowed by the V2 curriculum graph; do not skip or
silently reorder binding prerequisites.

This interaction lesson builds on the ability to emit a requested target without
changing it. If that prerequisite is not demonstrated, teach and assess that
bounded prerequisite first on the same accepted lineage. Do not assume Mentra
already knows ordinary language, the meaning of praise, or conversational norms.
The model is text-only: this lesson teaches written turn structure and does not
teach speech, listening through audio, or human social understanding.

## Lesson boundary and prerequisites

- This is one bounded instruction-following behavior, not general dialogue
  competence, open-ended conversation, semantic understanding, or a replacement
  for the required F1–F4/K0 curriculum.
- Use the existing accepted V2 checkpoint, its exact frozen tokenizer and model
  configuration, and the V2 accepted ledger. A development candidate, V1
  checkpoint, or fresh initialization is not a substitute.
- The teacher can choose instructional sequence and hints, but cannot change the
  objective, answer verifier, mastery threshold, held-out split, or promotion
  decision.
- Stop before any optimizer update if the accepted checkpoint/ledger cannot be
  restored and verified, the checkpoint lineage is stale, or the source and
  examination partitions cannot be demonstrated disjoint.

## Teaching progression

All stages use complete, connected exchanges. The model is prompted at a student
turn; the supervised target contains only the student's requested response and
the native end-of-turn marker.

1. **Demonstrate the turn contract.** A clear teacher cue, one short target, one
   student answer, and verifier-consistent feedback in the next teacher turn.
2. **Vary the cue.** Use distinct, natural teacher phrasings and target
   positions. Keep the required response unambiguous while varying punctuation,
   surrounding words, and whether a non-target decoy was mentioned.
3. **Identify emphasis among alternatives.** Contrast a previous item with the
   current emphasized item. Balance target position and cue families so neither
   position nor a lexical template alone predicts the answer.
4. **Continue the exchange.** Include prior correct turns and truthful teacher
   feedback as history. The current answer must follow the latest teacher turn,
   not an earlier target. Increase history length only within the declared
   lesson budget.
5. **Fade support.** Move from explicit “repeat this” wording to varied but
   still unambiguous emphasis cues. Do not include ambiguous, conflicting, or
   socially inferred instructions in this bounded lesson.

No stage may teach from sealed exam answers. The teacher may use a TRAIN error
to select another verified example or teaching strategy, but the model's
incorrect response itself never becomes a target.

## Data and feedback contract

Each authored interaction record must provide:

- stable item and source-family IDs; source/license/provenance and raw-source hash;
- split (`train`, lesson diagnostic, public validation, or sealed confirmation);
- full prior dialogue and current teacher instruction ending at the student turn;
- the one expected student response, its end-of-turn rule, cue family, target
  position, decoy status, history-turn count, and difficulty category;
- an independent deterministic verifier and the verified target reference used
  by the training interface.

Partition by **underlying scenario/source family before generating prompt
variants**. Keep all paraphrases, target permutations, decoy variants, and
dialogue continuations from one family in the same split. Then run normalized
prompt/target and structural deduplication across splits. Record hashes and
counts for every split before training.

Only TRAIN records may be used as `VerifiedTeachingTarget` sources. Diagnostic
items may inform the teacher's next instructional action, but are not update
targets unless separately present as authorized TRAIN records with independent
verification. Public validation and sealed confirmation are read-only. The
sealed catalog and answer key must not be loaded by lesson selection, training,
or public validation.

Feedback is generated from the verifier's result, not from the teacher's
expectation:

- exact requested content **and** valid native turn termination: the teacher may
  give the preregistered truthful success feedback;
- wrong content, extra content, missing termination, or malformed output: no
  praise; provide the preregistered neutral correction/hint sequence;
- uncertain or ambiguous grading: stop and record an evaluator/data error;
  never manufacture a positive example.

Feedback text is teacher context on later turns; it is never part of the
student's target for the current response.

## Evaluation and acceptance

Before selecting or scoring a candidate, freeze the item generator version,
split-family manifest, verifier, thresholds, decoding policy, per-category
minimum counts, and the checkpoint-bound evaluation configuration.

Report separately:

1. **Acquisition:** TRAIN exposure, optimizer updates, and training-target
   verifier results. Training loss is not mastery evidence.
2. **Public validation:** exact response and termination by cue family,
   target/decoy position, sequence length, and dialogue-history depth.
3. **Transfer:** sealed, unseen source families and cue phrasings; balanced
   cases where the correct response is not simply the last or only salient
   string. Score exactness, termination, extra-text rate, and each category
   separately.
4. **Retention:** measure every previously accepted skill using untouched,
   parent-relative checks before and after the lesson. Missing parent evidence
   is unavailable, never an implicit pass.
5. **Cost and lineage:** parent/child checkpoint and weight hashes, tokenizer
   and config hashes, data/split hashes, actual changed parameters, optimizer
   handling, examples/tokens/steps, runtime, hardware, and failures.

Promotion requires every preregistered new-skill and prior-retention gate to
pass on the same candidate checkpoint. A strong aggregate score cannot hide a
failed category. On failure, preserve the accepted parent, candidate, raw
responses, and report; diagnose only with permitted development evidence. Do
not weaken criteria, tune on the sealed set, or call a narrow pass general
dialogue understanding.

## Use of the existing V2 pipeline

The implementation path is the existing `mentra v2 adaptive-lesson --config`
composition described in
[adaptive lesson implementation status](ADAPTIVE_LESSON_IMPLEMENTATION.md):

1. resolve and hash-verify the accepted checkpoint from its ledger;
2. load only the authorized interaction TRAIN catalog and independently
   verified target references;
3. teach through bounded teacher decisions and the native student's
   unedited response;
4. apply only verified TRAIN target references through the existing native
   micro-update path, preserving optimizer continuity and the declared prior
   lesson rehearsal policy;
5. assess the immutable candidate against separate hash-pinned transfer and
   parent-relative retention catalogs; and
6. accept or reject through the existing V2 ledger path, preserving the parent
   on failure.

The current adaptive runner provides the orchestration, verified micro-updates,
candidate-bound probes, and answer-free session evidence. This document defines
the interaction-specific lesson and data contract; it does not claim those
lesson records or sealed catalogs have been authored or validated.

## Execution gate and current status

**Not executable in the current workspace.** The documented accepted V2 ledger
and checkpoint paths were checked and are absent:

- `output/v2/ledger/accepted.json`
- `output/v2/sentences/step-00000020.pt`
- `output/v2/root/step-00000020.pt`

The available teacher-repeat artifact is explicitly a fresh-root diagnostic and
is not an accepted V2 parent. No training, candidate creation, or promotion is
authorized by this specification. Execution can begin only after the
hash-verified accepted checkpoint and matching ledger are restored to an
authorized location and verified with the existing restore path.

## Related contracts

- [Academy learning contract](LEARNING_CONTRACT.md)
- [Curriculum–Teacher–Student contract](TEACHER_CONTRACT.md)
- [Adaptive lesson implementation](ADAPTIVE_LESSON_IMPLEMENTATION.md)
- [V2 checkpoint and continuation operations](../operations/V2_LANGUAGE.md)
- [Checkpoint artifact policy](../operations/CHECKPOINTS.md)
