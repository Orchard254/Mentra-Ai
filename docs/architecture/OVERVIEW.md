## M001 read-side integration (draft)

`memory.continual` stores original passages, compact notes and provisional overlap patterns. `memory.evidence` provides a *separate rule-based source retrieval* boundary with explicit evidence citations, denial/conflict/abstention statuses, and a `study-reading` command that exercises the full read/recall/review/query cycle. No path connects this scaffold to an accepted native neural weight update; the accepted F1 student and F2 qualification gates are unchanged.

# Maintained system architecture

**Owner-authorized product behavior:** [Mentra Academy](../product/LEARNING_CONTRACT.md) is a single student learning successive lessons with promotion exams and old-skill retention. The existing 16 domain boundaries support that learner; they are NOT sixteen separate grade models. The current diagram shows implemented native infrastructure only; no functional curriculum/continual-memory machinery is falsely implied.

See [the executable subsystem registry](../../architecture/modules.json), [module boundaries](MODULES.md) and [ADR 0003](adr/0003-subsystem-contracts.md). The project is organized by **16 stable responsibilities**, nine originally implemented domains, one read-side-only active memory prototype, and six reserved domains. No empty runnable stubs, and no renamed scientific achievements.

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

now implemented as a **separate reading prototype**: memory.continual (SQLite observations and compact notes, no student-weight updates)\nplanned: curriculum.planner, neural continual-retention integration, concepts, teachers, orchestration, observability, governance
academy loop: accepted checkpoint -> next lesson -> same native student update -> unseen exam + earlier-skill retention -> promote/rollback
```

`mentra` remains the **single public CLI**. Architectural reservations alone are not active teaching engines or valid proof of general intelligence. Exact same-data optimizer resume is operational; **new-dataset sequential learning and automatic promotion remain unimplemented**. Every new subsystem must bring independent tests and be exercised through the complete student model where relevant.

### Foundation development path

ADR 0005 adds bounded foundation lesson continuation inside the existing data,
training and evaluation domains. Parent weights, optimizer resets, replay and
retention are explicit. General K0→K1 continuation and official independent
promotion remain incomplete; the earlier gap descriptions refer to those APIs.
