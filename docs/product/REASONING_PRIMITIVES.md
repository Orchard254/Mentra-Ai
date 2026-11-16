# Foundation six-skill lesson pool

**Status (2026-11-17): prepared data only; no training, accepted checkpoint, or Academy stage.**

## What is in Foundation

`datasets/curricula/Foundation/` contains an owner-authorized extraction from the
owner-supplied Mentra Reasoning Primitives v0.1.0 archive:

- archive SHA-256: `1415d8f7cfc2fa17f70caa43671942471ab6bb647da7a7dc346b548fa14d915e`
- 23,891 TRAIN and 2,381 public DEVELOPMENT records
- six formal-reasoning skill families: `same_different`, `matching`, `position`,
  `quantity`, `ordering`, and `relationships`
- one external, read-only 2,400-record level-4 source-derived length probe

The original staged source folder was deleted after extraction at the owner's
direction. Each Foundation record retains its source record hash and the archive
hash in provenance.

## Use boundary

Foundation is the complete set of lesson material extracted from the
owner-supplied archive. It does **not** require agents to invent F2 copying, F4
transformations, K0, K1, or language-meaning datasets before using the available
material.

The initial available candidate is `V2/Foundation/F1/same_different`. The five
remaining skill slices are available for later use. A future lesson selects one
`lesson_id` from `manifest.json`, with its matching TRAIN and DEVELOPMENT
records; it does not train all six as one first lesson.

The public DEVELOPMENT prompts use a separate prompt form and are only a
diagnostic; they are not a sealed promotion exam. The external level-4 probe is
also not promotion-eligible because it is source-derived and shares the source
generator family.

Before any authorized training, provide a lesson-specific evaluation plan with an
independently verified, generator/template-isolated sealed exam, per-class
thresholds, and—after the first accepted lesson—rehearsal and retention rules.
See `datasets/curricula/Foundation/preregistration.json`.

## Integrity checks performed

- native V2 document schema and content SHA-256 validation
- no duplicate normalized text or ID across TRAIN and DEVELOPMENT
- no TRAIN/DEVELOPMENT text, family, or template-family overlap
- accurate storage locations, owner-authorization receipt, and source lineage

No tokenizer fit, training run, checkpoint promotion, or learning claim is
authorized by this package.
