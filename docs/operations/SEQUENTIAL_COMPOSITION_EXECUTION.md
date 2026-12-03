# Sequential-composition experiment — minimal reproducible execution path (research-only)

**Scope.** Adds one entry point, `scripts/sequential_compositional_experiment_execution.py`, on top of the
**unmodified** repaired S1→S2→S3 harness. It changes no hypothesis, condition, seed, endpoint or
statistical protocol. **Nothing here is executed by adding it; this document records how to run it and a
proposed compute budget. No training has been started; no sealed data; no accepted artifact is touched.**

## What it reuses (unmodified)

- `mentra.memory.sequential.run_condition_seed` — per condition+seed S1→S2→S3 acquisition; answer-masked
  whole-row `sample_rows_exact`; per-stage retention; `train_condition_accounted` (AdamW `weight_decay=0.01`,
  per-stage fresh optimizer, `clip_grad_norm=1.0`, `sampling="rows"`, CPU generator seeded by `seed`,
  **measured == nominal token budget enforced**); strict model-generated eval (`parse_response`); calibration
  (`model_calibration_report`, disjoint); `shortcut_baselines`/`relation_balance`; `_replay_accounting`.
- `mentra.memory.sequential.sequential_paired_report` — recomputes paired transfer+composition (Holm +
  Bonferroni; `mme=0.10`, `alpha=0.05`, `N=5`), retention/acquisition guardrails (margin `0.02`),
  `classify_result`; checks exactly 5 seeds × 4 conditions; **comparable total supervised-token budgets**
  across all 4×5; **identical composition shortcut baselines**; `status=research_only_not_accepted`,
  `learned_composition=UNVERIFIED`, `protocol=exploratory`.
- `scripts.sequential_compositional_experiment.verify_checkpoint_integrity` + `DEFAULT_CHECKPOINT`.
- `mentra.artifacts.language.load/restore_model/tokenizer_from_state/weights_digest` (`torch.load(weights_only=True)`,
  strict `mentra-native-v2`, tokenizer + weights sha re-verified); `mentra.artifacts.checkpoints.file_sha256`;
  `mentra.artifacts.language.atomic_json`.
- `mentra.curriculum.planner.accepted` (read-only; ledger digest + checkpoint + weights verified).
- `mentra.memory.synthetic.generate_synthetic/validate_synthetic_splits` (deterministic in-memory synthetic;
  disjoint identity/template/context/combination/calibration; no answer leakage; no sealed data; no sealed split).
- Existing dry-run `scripts/sequential_compositional_experiment.py` is **untouched and preserved**; its
  `--execute` is still rejected there.

## Fixed protocol (not overridable)

- Conditions: `("shared","shared-replay","shared-small","stable-adaptive")`; primary `stable-adaptive` vs
  `shared-small`; references `shared` + `shared-replay`. 
- Fixed paired seeds `11, 23, 37, 41, 59` (`N_SEEDS=5`, exploratory, **not confirmatory**); seeds not exposed.
- Stages `S1→S2→S3`; replay `shared-replay`, `REPLAY_FRACTION=0.15`, replay+new share one total; no replay at
  S1; exact 15% **not** guaranteed with whole rows (`exact_fifteen_percent_guaranteed=false`); measured
  achieved fraction reported per stage.
- `length<=512` (foundation context); `max_new_tokens=96`; strict 4-field response; no sealed data.
- **`steps` and `token_budget` are REQUIRED; no silent 4-step default research configuration.** Existing
  dry-run 4-step default is separate and unchanged.
- `leakage_clear` computed (split validation; calibration isolation); `negative_controls_flat` and
  `not_compute_only` are **OPTIONAL protocol gates** (Phase-1: NOT asserted before examining model-generated
  negative-control results; left UNADJUDICATED for later human review; not required for Phase-1 completion).
- `scientifically_accepted` is always **false**; research-only.

## Accepted base (read-only)

`output/character-cvc-assembly-v1/seed-42/step-00000720.pt`, verified against `output/academy/ledger/accepted.json`
(`accepted()`): `checkpoint_sha256=3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248`,
`weights_sha256=cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`, `tokenizer_sha256=f69101d4…`
(vocab 4096), profile `foundation`, **4,458,752 params**. Never written; `record_decision()` never called;
no promotion; `--checkpoint` must equal the accepted checkpoint.

## Safety + output isolation

Read-only accepted base; nothing accepted modified; protected snapshots (checkpoint sha, accepted-ledger sha,
base weights digest) verified **before and after**; **unique** `output/.../sequential-composition-<run_id>`
dir; `exist_ok=False`; **never overwrites**; refuses output inside accepted/checkpoint/ledger/`output/academy`/
dataset/source/archive dirs; atomic writes; raw evidence + report + manifest; **SHA-256 output hashes**;
**partial failure cannot produce a complete or scientifically-accepted report** — `PARTIAL_FAILURE.json`
(`complete=false`, `scientifically_accepted=false`, `status=research_only_incomplete`) + `evidence.partial.json`
are written instead of `report.json`/`manifest.json`; `sequential_paired_report` is only called after all 4×5
evidences succeed and totals match; **explicit `--execute` required**; existing dry-run + `--execute` rejection
in `scripts/sequential_compositional_experiment.py` preserved; no sealed access.

## Outputs (`<output_dir>/sequential-composition-<run_id>/`)

**Phase-1 (raw evidence collection + report-assembly prerequisites; NOT final scientific classification):**

- `evidence.json` — complete raw `ConditionSeedEvidence` per condition×seed (`as_dict`): per-stage acquisition
  loss before/after + change, acquisition accuracy/malformed/abstention + raw, retention measurements, training
  losses, replay accounting (measured supervised/answer/EOS/rows, new/replay, achieved fraction, nominal,
  replay membership), composition + unfamiliar + negative-control raw, rates, calibration (knownness+answer
  pairs, Brier/ECE, n), shortcut baselines, `total_supervised_tokens`, `trainable_parameters`, base sha
  before/after. Schema `mentra-sequential-composition-execution-v1`; flags `executed=true`,
  `negative_control_gate="unadjudicated"`, `final_classification="not_finalized"`, `scientifically_accepted=false`.
- `negative_control_examination.json` — examination of MODEL-GENERATED negative-control results from all 20
  condition-seed pairs; **gate NOT asserted** (`negative_controls_flat_asserted=false`); includes per-pair and
  aggregate accuracy/malformed/abstention rates; `note` documents that raw model-generated responses are not
  stored in `ConditionSeedEvidence`; only aggregate `negative_control_accuracy` metric is available.
- `report_assembly_prerequisites.json` — checklist of prerequisites for final report assembly (NOT the final
  adjudication): `ready_for_final_adjudication` boolean, detailed `issues` list, `checklist` of all conditions
  (complete evidence matrix, comparable budgets, leakage clear, protected artifacts unchanged, evidence saved,
  final adjudicator available, negative-control gate unadjudicated, all conditions/seeds/pairs present,
  identical shortcut baselines, required report args present, guardrails computable, primary endpoints computable).
- `manifest.json` — schema, `complete=true`, `scientifically_accepted=false`, `research_only`, `exploratory_only`,
  **exact configuration** (all knobs, fixed protocol, dataset sizes + sha256 dataset fingerprint, gates),
  checkpoint/tokenizer/weights fingerprints, **seed ids**, `final_classification="not_finalized"`,
  `negative_control_gate="unadjudicated"`, `negative_controls_flat_asserted=false`,
  `learned_composition="UNVERIFIED"`, `classification=null`, **actual supervised-token counts** (per pair + total +
  per 4×5; comparable; measured-not-nominal; `nominal_total_supervised_tokens_per_pair`), **runtime** (total +
  per-pair wall-clock; not reproducible), **output hashes** (sha256 of `evidence.json`,
  `negative_control_examination.json`, `report_assembly_prerequisites.json`, `manifest.json`),
  `protected_unchanged`, `accepted_artifacts_modified=false`, `sealed_access=false`, **provenance** (repo
  HEAD, python, platform, torch version, `torch_num_threads`, `torch_cuda_available`, dropout=0, report schema),
  `report_assembly_ready` (boolean from prerequisites check).
- `PARTIAL_FAILURE.json` / `evidence.partial.json` — on any partial failure; no complete report.

**NOT produced in Phase-1:** `report.json` (final scientific classification). Final adjudication via
`sequential_paired_report` is separated and requires human review of negative-control examination first.

## Proposed compute budget (defensible; EXPLORATORY ONLY; **not** silently the 4-step default)

**Model.** `LanguageModel`, profile `foundation`, vocab 4096, context 512, `n_layers=4`, `d_model=256`,
`n_heads=4`, `intermediate=768`, `dropout=0`, RMSNorm eps 1e-5, RoPE base 10000, tied embedding/head,
**4,458,752 params (~17.8 MB fp32)**; CPU-only here (torch 2.15.0+cpu, CUDA unavailable; 8 cores /
`torch_num_threads=4`; Python 3.14.7). 

**Dataset sizes** (`generate_synthetic`, `per_stage_train=8, per_stage_eval=4, composition=8, calibration=4,
negative_controls=4`): `n_training=24` (8/stage×3), `n_eval=14` (12 known + 2 unfamiliar), `n_composition=8`,
`n_calibration=5`, `n_negative_controls=16`, `combination_train=[]`, `combination_eval=8`. **S1 supervised =
84 tokens/row** (answer + EOS; measured); per stage ~8×~84 ≈ **672 supervised tokens** available; strict
4-field target; rows padded to length 512 (pads are processed in the Transformer but **not** counted as
supervised); `sample_rows_exact` samples whole rows (with replacement) + trims trailing answer on last row.
**Seeded sampling per stage** (`torch.Generator(cpu).manual_seed(seed)`); identical dataset reused; identical
splits; `_build_model` seeds `torch.manual_seed(seed)`; greedy model-generated eval; `dropout=0`.

**Training loop.** `train_condition_accounted`, AdamW(lr, `weight_decay=0.01`), grad-clip 1.0, per-stage fresh
optimizer, `sampling="rows"`, `token_budget>=2`, `replay_budget=int(token_budget*0.15)`, `current_budget=
token_budget-replay_budget`, **measured total == `token_budget*steps` per stage enforced**; 3 stages/seed;
4 conditions; 5 seeds. (Separate from V2 `training/`; no V2 checkpoint write; no sealed; synthetic-only.)

### Proposed steps + token budget per stage

**steps = 8, token_budget = 512, length = 512, learning_rate = 2e-4, max_new_tokens = 96** per stage,
per condition, per seed. **Not** the current `steps=4`/`token_budget=4096` dry-run default.
Rationale: per stage only ~672 supervised tokens exist; `token_budget=512`/step ≈ ~0.76 stage-epoch/step;
`steps=8` ⇒ **4096 nominal supervised/stage ≈ ~6.1 epochs** with replacement; enough for a tiny
(4.46M-param) model on a 2-feature + 4-field-format synthetic task to acquire S1/S2/S3 while staying
**exploratory**; `learning_rate=2e-4` = harness default; recorded, not tuned. Comparable totals are enforced;
nothing is expanded; hypotheses/conditions/seeds/endpoints/statistics unchanged. **A powered/confirmatory run
would need more seeds/steps but that would expand the experiment — out of scope.**

### Estimated total training workload (nominal supervised; measured == nominal enforced)

- Per stage: `token_budget × steps = 512 × 8 = 4096`.
- Per condition×seed (3 stages): `4096 × 3 = 12,288`.
- **4 conditions × 5 seeds × 3 stages = 60 stage-trains; total training steps = 480** (`8×3×4×5`).
- **Total supervised tokens = 4 × 5 × 12,288 = 245,760** (`nominal_total_supervised_tokens_per_pair=12288`;
  `measured_not_nominal=true`; comparable across all 20 pairs; shared-replay shares total: 15% replay/85% new
  at S2/S3, S1 no replay; nothing added).
- **Actual processed tokens ≥ supervised**: whole rows incl. prompt + answer + PAD to length 512 are forwarded;
  `replay_accounting` records actual `new_*`/`replay_*` answer/EOS/rows. **+ model-generated eval**, not
  counted as training supervised.
- **Eval per condition×seed = 43 `evaluate_strict`** (12 acquisition + 8 composition + 2 unfamiliar + 16
  negative-control + 5 calibration) + `_loss`; **860 `evaluate_strict` total**; each greedy **up to
  `max_new_tokens=96` single-token forwards** (stops at EOS; accepted model often emits EOS immediately →
  `malformed`); `_loss` (`evaluate_windows`) on acquisition/retention. Eval cost can dominate CPU.

### Expected runtime + memory (ESTIMATES; stated assumptions; **not measured**; not reproducible; CPU-only)

Environment here: torch 2.15.0+cpu, CUDA unavailable, 8 cores / 4 threads, Python 3.14.7; **no GPU**.
**Read-only `no_grad` forward-only microbenchmark (NOT training; nothing written; not the experiment):**
~8,000–12,000 tokens/s; ~0.25–0.5 s/forward for ~3–4k-token batch (6–8×512); `evaluate_strict` ~0.1 s on
the accepted model (EOS-first→empty→malformed) but **worst case ~96×single-token forwards ≈ seconds each**;
`model_generated_response` has **no KV cache** (re-forwards whole prompt per token; known-failure memory:1142);
~12% core utilization noted. **No backward was run; no optimizer; no checkpoint written; accepted artifact
unchanged; no sealed data.**

Assumptions: backward ≈ 2× forward; per training step ≈ 3× forward over ~3–4k processed tokens; CPU throughput
~8k–12k fwd tok/s; eval ~0.1 s → seconds/example; no I/O contention; no GPU; small batch; deterministic CPU.

- **Training**: 480 steps × ~0.75–1.5 s ≈ **~6–12 min**.
- **Eval**: 860 `evaluate_strict` (+ `_loss`); **~1.5 min if EOS-first → worst-case ~10–45+ min**; total eval
  variable by learned behavior.
- **Total exploratory**: **~15–60 min wall-clock** on this CPU (wide; **cannot verify without execution**;
  runtime recorded per pair + total, not reproducible). Memory **~0.5–1.5 GB RAM** (17.8 MB params + ~53 MB
  AdamW + ~18 MB grads + one `deepcopy` per pair + activations batch×512×256 + `[batch,512,4096]` logits +
  CE + autograd; CPU, no GPU memory); **no trained artifacts written** (research outputs only under output dir).

### Whether the proposed run is exploratory only

**Yes.** Protocol `exploratory`; `N_SEEDS=5` **exploratory, not confirmatory**; `learned_composition=UNVERIFIED`;
`status=research_only_not_accepted`; `scientifically_accepted=false`; no promotion; no accepted mutation; not a
model-learning claim; a real research result requires later owner review + authorized confirmatory design
(**out of scope**).

## Exact commands (listed; **NOT executed in this task**)

Prereqs: repo at the experiment commit; `pip install -e '.[dev]'`; accepted checkpoint + `output/academy/ledger`
provisioned read-only; nothing sealed; ample disk; CPU torch.

```bash
# 0. Preserved dry-run + safety (unmodified existing entry point; no training; no writes; --execute rejected here):
python scripts/sequential_compositional_experiment.py --dry-run \
  --checkpoint output/character-cvc-assembly-v1/seed-42/step-00000720.pt \
  --checkpoint-sha256 3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248 \
  --steps 8 --token-budget 512 --length 512 --learning-rate 2e-4

# 1. NEW Phase-1 research-only execution path (REQUIRES explicit --execute; steps + token-budget REQUIRED;
#    not run here; separate explicit owner authorization required before any training; do not use sealed data;
#    do not promote; negative-controls-flat and not-compute-only are OPTIONAL for Phase-1 and NOT passed here;
#    they remain UNADJUDICATED until human examines negative_control_examination.json):
python scripts/sequential_compositional_experiment_execution.py --execute \
  --checkpoint output/character-cvc-assembly-v1/seed-42/step-00000720.pt \
  --accepted-ledger output/academy/ledger \
  --checkpoint-sha256 3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248 \
  --tokenizer-sha256 f69101d4764a8cbd4f7e84dae84df17c2c46d57923c44f5b70abc371481f36ad \
  --output-dir output/sequential-composition-research \
  --steps 8 --token-budget 512 --length 512 --learning-rate 2e-4 --max-new-tokens 96 \
  --per-stage-train 8 --per-stage-eval 4 --composition 8 --calibration 4 --negative-controls 4
```

**Phase-1 outputs** (no `report.json`): `evidence.json`, `negative_control_examination.json`,
`report_assembly_prerequisites.json`, `manifest.json`. The accepted checkpoint, tokenizer, `accepted.json`,
curriculum and source are untouched; nothing is pushed/merged. Final scientific classification via
`sequential_paired_report` is separated and requires human review of `negative_control_examination.json` first.

## Tests

`tests/unit/test_sequential_compositional_experiment_execution.py` (no real training; deterministic fake
`run_condition_seed`; real read-only accepted checkpoint; real `sequential_paired_report`): orchestration
(4×5×3; identical splits/budgets; fixed protocol; measured totals; replay 15%; no caller overrides), **Phase-1
outputs** (`evidence.json`, `negative_control_examination.json`, `report_assembly_prerequisites.json`,
`manifest.json`; **no `report.json` in Phase-1**), `negative_control_gate="unadjudicated"`,
`final_classification="not_finalized"`, `negative_controls_flat_asserted=false`, per-stage + control +
calibration + shortcut raw evidence, reproducibility (byte-identical `evidence.json`/`negative_control_examination.json`/
`report_assembly_prerequisites.json`; matching sha256 output hashes; recorded config/fingerprints/
seeds/token counts/runtime; unique dirs), fingerprint + accepted immutability, **failure handling** (pair
failure; report failure; unequal totals → no complete/accepted report; `PARTIAL_FAILURE.json`; protected
unchanged), **output isolation** (unique; no overwrite; refuses protected roots; only Phase-1 outputs;
nothing accepted written; no `record_decision`), no silent 4-step, explicit `--execute`, **preserved
existing dry-run + `--execute` rejection**. Run:
`python scripts/run_affected_tests.py scripts/sequential_compositional_experiment_execution.py`.
