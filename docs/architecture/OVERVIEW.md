# Maintained system architecture

**Owner-authorized product behavior:** [Mentra Academy](../product/LEARNING_CONTRACT.md) is a single student learning successive lessons with promotion exams and old-skill retention. The existing 16 domain boundaries support that learner; they are NOT sixteen separate grade models. The current diagram shows implemented native infrastructure only; no functional curriculum/continual-memory machinery is falsely implied.

See [the executable subsystem registry](../../architecture/modules.json), [module boundaries](MODULES.md) and [ADR 0003](adr/0003-subsystem-contracts.md). The project is organized by **16 stable responsibilities**, nine implemented and seven reserved. No empty runnable stubs, and no renamed scientific achievements.

## Currently maintained native path

```text
licensed/verified text -- data.corpus -- tokenization.byte -- modeling.transformer
                               |                                  |
                               +------- training.trainer ---------+
                                          |         |
                              evaluation.metrics  artifacts.checkpoints
                                                        |
                                                 inference.generate
                                                        |
                                                   interfaces.cli

infrastructure.doctor --> original native model gradient smoke

planned within existing contracts: curriculum.planner, memory.continual, concepts, teachers, orchestration, observability, governance
academy loop: accepted checkpoint -> next lesson -> same native student update -> unseen exam + earlier-skill retention -> promote/rollback
```

`mentra` remains the **single public CLI**. Architectural reservations alone are not active teaching engines or valid proof of general intelligence. Exact same-data optimizer resume is operational; **new-dataset sequential learning and automatic promotion remain unimplemented**. Every new subsystem must bring independent tests and be exercised through the complete student model where relevant.

### Foundation development path

ADR 0005 adds bounded foundation lesson continuation inside the existing data,
training and evaluation domains. Parent weights, optimizer resets, replay and
retention are explicit. General K0→K1 continuation and official independent
promotion remain incomplete; the earlier gap descriptions refer to those APIs.

## V2 implementation contract

Issue [#143](https://github.com/Orchard254/Mentra-Ai/issues/143) selects a new native
language-model lineage; [ADR 0007](adr/0007-native-language-student.md) records its fixed
architecture, compatibility boundary and proposed separate V2 curriculum amendment.
Issue #144 PR A must be reviewed before tokenizer/model implementation (B1/B2).
Then implement #145 → #146 → #147 → #148 with local tests and separate reviewed PRs.
This queue does not promote V1 F2, transfer V1 F1 mastery to V2, pass G00 or create
a canonical V2 checkpoint. Existing evidence and accepted V1 records remain pinned.
