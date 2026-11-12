# ADR 0004 — One continuously educated student and competency-based progression

- **Status:** Accepted (owner decision, 2026-11-12)
- **Scope:** Product/training behavior across existing modules; no source architecture restructuring in this ADR
- **Authority:** [Mentra Academy learning contract](../../product/LEARNING_CONTRACT.md)

## Context

Early Mentra work demonstrated positive, bounded reuse and faster target acquisition in some experiments, but sequential updates often forgot previous skills. Some historical and rebuilt planning described curriculum/continual learning as a separate optional research track. The owner clarified the intended model explicitly: similar to learning through Kenyan kindergarten and 8-4-4 education, one student learns basic symbols first, combines them into words and relationships, is examined before progression, then retains and uses prior education in more advanced subjects.

The active trainer's exact same-dataset resumption is useful for recovering interrupted training, but does not continue to a different lesson dataset. The curriculum and memory domains exist as reserved architectural responsibilities, not working mechanisms.

## Decision

1. **Canonical training method:** one project-owned neural student, initialized at the origin of a tracked model lineage, sequentially taught a series of prerequisite-tagged, legally usable lessons.
2. **Progression:** begin with K0 alphabet identity, case, ordering and missing-letter tasks; test unseen examples with a preregistered per-family mastery threshold (initial proposal ≥95%); progress K1 blending, K2 meanings/relations, sentences, paragraph composition and increasingly advanced subjects. Model stage names do not represent human school time.
3. **Same student:** each subsequent lesson updates previously accepted native neural weights, with explicit parent/child checkpoint hashes. Optimizer state handling across lessons is documented; a separate controlled lesson-transition path must not disable same-corpus resume integrity.
4. **Graduation:** independent new-skill held-out exam **and** all relevant previous-skill retention tests; a failing candidate cannot overwrite the last accepted student. Retention mechanisms may be refined as interference is measured.
5. **No premature claims:** improved new-target acquisition steps, overall training data, teacher cost, wall-clock speed, total resources and scientific transfer are distinct metrics. Historical V0.46-a2 positive completed-seed transfer is preserved with its incomplete-run/all-in-cost caveats, as are V0.45 negative transfer and V53/V54 symbolic verifier-query reductions.
6. **Separate advanced qualification:** G05 and G08 remain stricter scientific tests (five skills, strong controls, no old labeled rehearsal in claimed protocol, total efficiency); failure to prove scientific superiority does not make progressive learning optional.
7. **Frozen module boundaries:** implement within the registered 16 domains. No stage-named Python folders, duplicate grade models, model-version file proliferation, or placeholder source modules.

## Consequences

AI agents must read the binding learning contract, update G01/G02/G03 evidence based on real trained weights, preserve immutable research findings and checkpoint histories, and decline to report mastery from tokenization, copying or docs-only PRs. CI credit exhaustion permits independently verifiable agent-runner tests, not fabricated green GitHub Actions status.

Actual working lesson continuation, mastery exams, safe retention, and automated promotion **remain to be implemented and independently tested**. This ADR changes the design requirement and instructions, not the present model's capability.
