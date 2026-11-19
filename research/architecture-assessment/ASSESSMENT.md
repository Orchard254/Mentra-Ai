# Architecture assessment — context-sensitive representation availability

Status: **investigation only**. No code, architecture, checkpoint, ledger or
training behaviour has been changed. Written 2026-11-19 from read-only evidence.

## Baseline correction (important)

The brief names `V2/Academy/F3/relationships` (`ba465456…`) as the accepted
student. Under the current `AGENTS.md`, that F-series foundation is **archived
V1 history** and is not the active track. The authoritative baseline is the
active V2 ledger (`output/academy/ledger/accepted.json`), currently
`V2/comprehension/facts` (`3092a6e1…`), with the full accepted chain of V2
lessons (greetings → roles → word classes → transformations → construction →
paragraph → context facts). This assessment uses that real baseline.

**Profile correction (verified from checkpoint, not source defaults).** The
accepted checkpoint's own `config` is `profile: foundation`, `n_layers: 4`,
`n_heads: 4`, `d_model: 256`, `context_size: 512`; its tensors are four
`blocks.*.attention.qkv.weight` of shape `(768, 256)` and four
`blocks.*.attention.output.weight` of shape `(256, 256)`. Therefore the active
student has **16 attention-head instances (4 layers × 4 heads)**. The
canonical V2 **target** profile is 6 × 6 = 36 instances; the earlier statement
of "16 heads" was correct for the active checkpoint but wrong as a claim about
the architecture generally. Any experiment must read `config` from the actual
checkpoint: 16 instances here, 36 if a target-profile student is used later.

## A. Existing architecture mapping (verified in source)

| Responsibility | Actual component | Evidence |
|---|---|---|
| Representations | `modeling/language.py`: `LanguageConfig` L12–44, `Attention` L68–86, `LanguageBlock` L89–102, `LanguageModel` L105–142, `parameter_count()` L141 | Canonical **target** profile is 6 layers × 6 heads = 36 head instances; the **active accepted checkpoint** uses the **foundation** profile (verified below): 4 × 4 = 16. RoPE, RMSNorm, SwiGLU |
| Contextual updates | `data/documents.py:answer_windows()` L97–150; `training/language.py` L209–220, L241–256; `inference/language.py:sample()` L45–76 | answer-mask is a loss-mask only; sampling clamps to context |
| Learning | `training/language.py:train()` L84–310, `LanguageOptions` L21–64, `learning_rate()` L75–81; `training/continuation.py:continue_lesson()` L24–72; `training/teacher_updates.py` L44–232 | AdamW on all params; fresh optimizer on continuation; 15% replay; verified micro-updates |
| Memory/retention | `artifacts/language.py:save/load/restore_model` L142–218; `curriculum/planner.py:RetentionPolicy/verdict/record_decision` L16–112; `evaluation/language.py:assess()` L57–117 | parent pointers, hash chain, before/after dev loss; no dedicated memory module |
| Relationships/roles | `teachers/contracts.py:ConceptObjective, CurriculumContext` L71–231; role lessons in `scripts/semantic_roles.py` | prerequisite graph + learned role identification from word order |
| Evaluation | `evaluation/language.py:next_token_metrics/surface_metrics/assess`; `evaluation/academy.py:evaluate_probes()` L68–101; `scripts/kicd_stage_qualified.py:exam()` | exact-match generation exams, unseen-combination splits |
| Parameter updates | `modeling/language.py` L114 tied embedding/head; `training/language.py` L195, L265, L272–274 | whole-model AdamW, gradient clip, real-weight-change guard; no frozen groups |

**Reserved (README-only, not implemented):** `src/mentra/memory/README.md`,
`src/mentra/concepts/README.md`; registry `architecture/modules.json` L91–104.
Any "selective memory" or "concept representation" mechanism would activate a
reserved domain and therefore needs an ADR, contract tests and manifest change.

## B. Research-to-architecture mapping (verified sources)

Primary sources checked: context selectivity / dynamic availability
(arXiv:2306.01690; *Neural Networks* 192 (2025) 107728); metaplasticity
(Abraham & Bear 1996; Abraham 2008); MESU (arXiv:2312.10153, 2504.13569);
Stability through Plasticity (PNAS 122(45) 2025, 10.1073/pnas.2500077122);
PCGrad (arXiv:2001.06782); GEM (arXiv:1706.08840); EWC (arXiv:1612.00796);
SI (arXiv:1703.04200); MAS (arXiv:1711.09601); MER (arXiv:1810.11910);
DEN (arXiv:1708.01547); Progressive Networks (arXiv:1606.04671).

| Principle | Mentra already supports | Missing | Adaptable from existing | New mechanism | CPU/arch cost |
|---|---|---|---|---|---|
| Retrieval availability (use without rewrite) | Answer-masked windows, head-level attention, greedy sampling | Head/group gate at inference | `Attention` L68–86, `sample()` L45–76 | inference gate on existing activations | negligible |
| Learning availability (gate plasticity) | Whole-model AdamW, replay counters | per-group gradient mask | `train()` L195–270 | grad hook on selected projections | low |
| Metaplasticity / availability state | 15% replay, loss-history, `optimizer_reset_at_lesson` | persistent per-group availability variable | checkpoint state dict | scalar per group, updated from evidence | low |
| Context selectivity (Barry et al.) | answer cue, task `lesson_id` | explicit context signal + neuron eligibility | lesson IDs, answer prefix | context vector from existing activations | medium; requires hand-crafted context in the paper |
| MESU (uncertainty) | checksums, histories | per-parameter uncertainty + weight sampling | — | variance state, K=5–10 samples | high (multiple forwards) |
| Stability through Plasticity (PNAS) | functional retention measured by exams | constant-function manifold diffusion | exam-based function comparison | — | not backprop-compatible; conceptual only |
| PCGrad | replay + gradient loop | per-task gradients, projection | replay rows as pseudo-tasks | projection step | medium; multiple backwards, O(T²) |
| GEM | prior dev rows | episodic gradient store + QP | retention dev sets | constrained projection | high; QP over memory |
| EWC / SI / MAS | dev-loss retention gate | parameter importance + O(P) snapshot | ledger's before/after loss | importance accumulator | low–medium; O(P) memory |
| MER | replay, continuation | inner-loop second-order grads | replay channel | meta-objective | high |
| DEN / Progressive Nets | immutable parent chain, branching checkpoints | dynamic growth / lateral adapters | checkpoint lineage | new columns or units | high; breaks fixed config, needs owner direction |

**Interpretation.** The cheapest credible test is the first row pair: inference
gating plus gradient masking over the active checkpoint's 16 head instances
(4 × 4; 36 if a target-profile student is used), with availability
scalars persisted in the checkpoint state. It matches the paper's core
distinction (reuse vs modification) without adopting its hand-crafted context
signal or neuron-wide consolidation. Importance-based methods (EWC/SI/MAS) are
a fallback if gating fails, but they need O(P) state and task boundaries.
MESU, GEM, MER and expansion methods are not justified on this CPU budget
before the cheap test.

**Caveats.** Gradient alignment estimates local update compatibility, not
semantic similarity. "Representational drift" is not automatically forgetting:
Mentra already compares function (exams) rather than raw weights
(`planner.py:26–45`), which is the correct principle from the PNAS paper.
No paper here proves a specific combination will work for this student.

## C. Minimal proposed architecture (not implemented)

Operationalise "representation groups" as the **active checkpoint's 16
attention-head instances (4 layers × 4 heads, verified from its config)** —
no new parameters, no new modules, no shape change. Test two independent
controls over those groups:

- **Retrieval availability**: inference-time head gating/ablation, driven by
  existing activations (no learned controller).
- **Learning availability**: gradient masking on selected head projections
  during the lesson, so a group can be reused without being rewritten.

All other mechanisms stay as-is: frozen tokenizer, same `LanguageConfig`,
same `LanguageOptions` constraints, same 15% replay, same ledger gates. This
deliberately avoids activating the reserved `memory`/`concepts` domains and
avoids parameter growth.

## D. Experiment specification

**Arms, all forked from the accepted parent, identical seed 42, steps, tokens,
replay and data:**

- **A0 baseline** — standard continuation on a new grammar lesson.
- **A1 dynamic availability** — same lesson; head groups gated at inference and
  gradient-masked during the lesson where evidence predicts interference.
- **A2 coordination-only** — target head groups frozen; remainder must
  coordinate with fixed representations.
- **AU control** — equal-step equal-token unrelated canonical TRAIN lesson.

**Measurements:** grammar learning exact-match; generalisation to unseen
sentence structures; role reversal (agent/patient swap); retention of every
prior exam with termination 1.0 and letters loss ≤ +0.40; ability to learn an
additional capability at fixed budget; parameter count (`parameter_count()`)
and changed-tensor digest; CPU steps/tokens/elapsed/weight bytes.

**Controls:** no exam data in gradients, no teacher model, isolated output
directories, `ledger_lock` for any decision, accepted parent never overwritten.

**Failure conditions:** A1 ≤ A0 on unseen structures or role reversal;
AU ≈ A1 (gain is just extra steps); any prior exam below its recorded bar;
gain disappears under head ablation (confound); parameter count or config
changes (invalid).

**Evidence required to advance:** A1 > A0 on both unseen structures and role
reversal, all retention intact, equal cost, ≥2 seeds, and group ablation
causally removes the gain. Only then consider specialisation; expansion only
after saturation plus documented rationale and explicit owner direction.

## E. Risks and unresolved questions

- "Representation group" and "availability" are **not defined** in the repo;
  the head-grouping choice is an assumption; the active checkpoint is verified
  as 4 × 4 = 16 instances, while a target-profile checkpoint would have 6 × 6 = 36.
- Head-to-skill attribution may be unstable; a cue confound could fake a gain.
- Gradient similarity is local update compatibility, **not** semantic similarity.
- Replay drift and the +0.40 pathway tolerance complicate retention attribution.
- CPU-only budget: no expensive per-task gradient banks without a cheap subset.
- The brief's five failure categories (coordination, sharing conflict,
  insufficiency, data failure, capacity shortage) need a diagnostic order
  before any expansion claim; training accuracy alone is not evidence.

## F. Recommendation

Run **D** as the smallest evidence-supported test of context-sensitive
representation availability, with the accepted V2 student intact. Do **not**
implement A1/A2, activate reserved domains, add parameters, or change the
ledger until this assessment and the experiment have been explicitly approved.
A larger or more complicated architecture is not an improvement by itself.
