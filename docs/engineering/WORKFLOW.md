# Software engineering workflow — humans approve resources, agents write code

## Change lifecycle

1. **Specification:** agent opens a single issue/task with a user-visible outcome, success/failure tests, affected modules and risk. Architecture changes require an ADR.
2. **Implementation:** agent works on a short-lived branch. Keep independent changes separate. Do not rewrite main or archive history.
3. **Review:** tests, secure input/data checks, reproducibility, diff review, benchmark provenance, and rollback. PR template is mandatory.
4. **Integration:** merge after required checks; when hosted CI cannot run because GitHub Actions credits are exhausted, require reproducibly executed tests in a trusted coding-agent environment, attach exact command/log/exit-code/source-SHA evidence, require independent review and explicitly record hosted CI blocked. Do not merge unattended until branch protection and permissions are verified. There is no automatic scientific qualification by merging.
5. **Release:** tag only an independently tested model binary, attach checksum/model card, data license/provenance and benchmark card. An unqualified student is not a production release.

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
