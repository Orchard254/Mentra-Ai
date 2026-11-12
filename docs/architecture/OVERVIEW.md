# Maintained system architecture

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

future: concepts/curriculum/teachers/memory/orchestration/observability/governance
```

`mentra` remains the **single public CLI**. Architectural reservations alone are not active teaching engines or valid proof of general intelligence. Every new subsystem must bring independent tests and be exercised through the complete student model where relevant.
