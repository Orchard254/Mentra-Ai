# Software engineering workflow — humans approve resources, agents write code

**Learning mission:** [Mentra Academy](../product/LEARNING_CONTRACT.md) is mandatory. Agents work on **one evolving student** with prerequisite lessons, held-out exams and retention gates. A lesson training PR is NOT done unless it advances the accepted checkpoint lineage on actual new material or explicitly establishes K0 mastery. Scientific efficiency claims require matched cost comparisons but are not prerequisites for adopting the owner's curriculum.

## Before every learning PR — start at the student's demonstrated level

The binding novice sequence is K0.P0 raw-symbol copying → K0.P1 SAME/DIFFERENT → K0.P2 ordered JOIN → K0.P3 REVERSE/REPEAT → K0.P4 symbolic relations → K0.A0 ordered alphabet → K0.A1 26-member inventory → K0.A2 case distinction → K1 combining known units. See [ADR 0005](../architecture/adr/0005-novice-pattern-prerequisites.md) and its updated sequencing in [ADR 0006](../architecture/adr/0006-relational-foundations-before-language.md). Every author must identify what representation the model is already able to use; an English instruction and its answer words cannot be the first required skill. A copied token is not proof of abstract pattern recognition. The curriculum planner blocks unsupported advanced stages, and public diagnostics never grant accepted-checkpoint lineage.

## Change lifecycle

1. **Specification:** agent opens a single issue/task with a user-visible outcome, success/failure tests, affected modules and risk. Architecture changes require an ADR.
2. **Implementation:** agent works on a short-lived branch. Keep independent changes separate. Do not rewrite main or archive history.
3. **Review:** tests, secure input/data checks, reproducibility, diff review, benchmark provenance, and rollback. PR template is mandatory.
4. **Integration:** merge after required checks; when hosted CI cannot run because GitHub Actions credits are exhausted, require reproducibly executed tests in a trusted coding-agent environment, attach exact command/log/exit-code/source-SHA evidence, require independent review and explicitly record hosted CI blocked. Do not merge unattended until branch protection and permissions are verified. There is no automatic scientific qualification by merging.
5. **Release:** tag only an independently tested model binary, attach checksum/model card, data license/provenance and benchmark card. An unqualified student is not a production release.

## Additional definition of done for learning PRs

- A lesson ID, subject, prerequisites, task/data provenance and split hashes; licensed or agent-authored examples.
- Source weights inherited from last accepted student checkpoint, not silently reinitialized (except K0 fresh-lineage origin), with actual native parameter-update evidence.
- A preregistered unseen new-skill examination, **old-skill retention check** at every transition, and fail-closed promotion or clear rollback outcome.
- Separate record of *target acquisition steps*, total educational/teacher data, time and costs; no broad learning-speed claim inferred from a single short path.
- No claims of working continual learning from the existing exact-same-corpus `--resume-from`; the changed-dataset continuation feature is currently missing.

## Definition of done

- Completed, executable behavior meeting explicit acceptance criteria.
- Relevant unit + integration + safety tests, including past-regression tests and negative behavior.
- No leaked train/validation/test data; no secrets or large generated files committed.
- `mentra doctor` and `pytest -q` successful (or exact documented blocker).
- Reproducible logs, source SHA, dependencies and numeric evidence if claiming an AI capability improvement.
- Updated docs, code ownership, impact, rollback and resource/cost disclosures.
- Independent review notes on dangerous operations, external APIs and GPU cost.

## Work allocation

**AI agents own:** design, source changes, tests, debugging, dataset generator/verifier code, experiments possible in an authorized environment, PRs, docs, releases and operational tooling.

**Owner handles only:** credential creation/connection, Colab or compute account authorization, optional paid resource approval, relevant non-automatable user decisions. Do not ask the owner to edit Python, run Git commands or debug notebooks manually.

Agents are not automatically running in the background just because this repo contains `AGENTS.md`. A connected execution environment or specifically authorized automation is required to execute tasks; GitHub Actions handles tests, not unattended AI coding.

## Stable mechanism architecture

For any code task, agents must identify the registered subsystem from `architecture/modules.json`, extend canonical files with stable names, create/adjust `tests/unit/test_<subsystem>.py`, and run architecture gates. Activation of a reserved mechanism requires a real implementation and tested behavior; no placeholder classes or task-numbered modules. See [module map](../architecture/MODULES.md).
