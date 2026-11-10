# Mentra: what can actually be borrowed from published frontier-model research? (2026-11-10)

**Evidence and limits**: GPT-6 Astra, GPT-6.1 Sol and GPT-6 Luna have public product descriptions and system cards, not comprehensive training code, model weights or a complete discloseable architectural blueprint. This is a proposal for **testable mechanisms**, NOT a claim that Mentra reproduces GPT-6 architecture.

## 1. Verifiable outcomes and reinforcement learning

OpenAI's public October 2026 GPT-6 training disclosure says reasoning models are trained through reinforcement learning, learning to refine reasoning, try strategies and recognize errors. DeepSeek-R1's peer-reviewed technical work documents RL for verifiable tasks without supervised reasoning traces. 

Sources:
- https://deploymentsafety.openai.com/gpt-6-october/model-data-and-training
- https://www.nature.com/articles/s41586-025-09422-z
- https://github.com/deepseek-ai/DeepSeek-R1

**Mentra adaptation**: build a teacher/verifier that returns **only final success/failure or counterexample** for a new relation; test REINFORCE/GRPO-like small-batch policy improvement against supervised cross-entropy under an identical *total evaluator-call* budget. Never infer undisclosed GPT-6 algorithms from the marketing or system card. Verifier-generated labels are supervision and must be counted.

## 2. Low-rank updates and protected subspaces

Published work studies LoRA (small low-rank task weight updates), OPLoRA (projecting updates away from top pretrained singular directions), and JANUS-LoRA (orthogonal-gradient constraints plus feature separation). These are *public research*, not necessarily specific GPT-6 mechanisms.

Sources:
- https://ojs.aaai.org/index.php/AAAI/article/view/40703 (OPLoRA, AAAI 2026)
- https://proceedings.mlr.press/v306/chen26fz.html (JANUS-LoRA, ICML 2026)
- https://proceedings.iclr.cc/paper_files/paper/2026/hash/12202970782399ee67981dc5269c3b8a-Abstract-Conference.html (Meta-UCF, ICLR 2026)

**Mentra adaptation**: V44 implements a 4-rank QKV delta (384 values) +128-factor readout **without a new lookup embedding**. Compare pretrained rank-4 against pretrained rank-0, random-initialized rank-4 and scrambled intervention IDs. Future V45 could compare ordinary and orthogonally projected low-rank updates, checking old output retention *when the update is actually activated on old tasks*; mere freeze is not consolidation. Meta-UCF's task-conditioned adapter generation suggests later experiments on shared adapter banks, with costs charged and novel-task IDs held out.

## 3. Routing easy/hard work and efficiency accounting

The public GPT-5 system card documents a fast reasoning-model router, and GPT-6.1 Sol's documentation stresses quality/cost and evaluation across reasoning effort settings, but neither discloses a plug-and-play continual learning scheme.

Sources:
- https://openai.com/index/gpt-5-system-card/
- https://openai.com/index/introducing-gpt-6-1-sol/

**Mentra adaptation**: learn an *uncertainty-calibrated route* to small existing skill heads for routine tasks; call a slower teacher/verifier only for ambiguous or novel inputs. Study end-to-end cost including errors, false confidence, and teacher calls, rather than just prediction speed. New context routing does **not** prove improved representation learning.

## 4. Teacher-student distillation

DeepSeek-R1 publicly released distilled small reasoning models; this supports the pragmatic approach of letting a strong model generate **verified trajectories or counterexamples** for a small student. It does not show that a 30M-parameter or 8k-parameter student will inherit complex general reasoning by copying teacher outputs.

Sources:
- https://deepseek.com/en/news/deepseek-r1/
- https://github.com/deepseek-ai/DeepSeek-R1

**Mentra adaptation**: try a teacher that selects minimal counterexample pairs on which the student fails. Match total teacher-query budgets against random sampling and ordinary active learning. No answer explanations or teacher chain-of-thought need be supplied; use task outcomes and tests instead.

## Decision order

**First:** resolve the contradiction in V40-V43 double-application verb intervention (corrected in V44 only), then accept or reject V44 native QKV LoRA under prospective five-seed controls. **Second:** compare low-rank placement (QKV vs MLP vs input) and shared-space interference using new development seeds; freeze the choice before confirmation. **Third:** trial verifiable reward on a tiny relational curriculum, while preserving a supervised-control branch and strict label/compute budgets. **Fourth:** use task-conditional routing only after multiple actual native learned skills reliably exist. No claim of GPT architectural copying.
