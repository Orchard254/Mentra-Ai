# Mentra V17 — prospective neural capacity/reuse evaluation (2026-11-09)

**PRE-FRESH COMMIT LOCK.** Research only; additive to draft PR #26; do not merge. This is the concise remote preregistration. Full original protocol and executable files were written and locally tested before this commit, and are supplied as separately downloadable evidence. Original MentraLM, Foundation V1, and V14–V16 files MUST remain unchanged. **No fresh scores may inform model selection.**

## Frozen code/source identity (local workspace)
- `mentra/neural_capacity_reuse.py` exact UTF-8 SHA256 `14ab5e175735b3b307b1f02c7180d59a9bcbdb7f75c0a6a197f5a4a3c4f5e729`; expected Git blob `7f9bffa61873c9b9e262e02cf603519747de7d3b`.
- `mentra/neural_capacity_reuse_study.py` SHA256 `ff9978ec27ef7574e5aeb436db14cf352f22b9d553730c4d0ab44266157d5c6f`; expected Git blob `5d4c99fbc06eb0a1cbb0b9cb9d80ab4a75057f56`.
- `tests/test_neural_capacity_reuse.py` SHA256 `3e6a4402c8e34a8623f336d539cfdc30d90ddadc6074c7561ddf69bbe0a6c91c`; expected Git blob `ff3398c47851b6dcd854f3c8fa6dcf3672aa0ade`.
- Detailed 9,475-byte local protocol `NATIVE_CAPACITY_REUSE_V17_PREREG_2026-11-09.md` SHA256 `10cbda2e3d168207f3daa795f66f44ad30b7b8aeb867676d2f01869d9cc36787`.
- Native `mentra/model.py` reference Git blob `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`.

## Setup locked before fresh seeds
Inspect development seeds **35101–35103**, **238/238 local V5–V17 tests passed**. Reserve five untouched fresh seeds **35201–35205**; run all with no replacements. Real gradient-trained frozen MentraLM source OR(bit0,bit1), **80 steps ×batch32 =2560 supervised source presentations** per seed. All subsequent tasks use predicted source probability plus raw task operand (EXPLICITLY provided: this is a strongly structured and privileged input). 48 source training inputs, 16 entirely heldout. Seven fixed tasks in order XOR(source,bit2), AND(source,bit3), OR(source,bit4), XOR(source,bit5), AND(source,bit2), OR(source,bit3), XOR(source,bit4). Each current task has 20 training states +4 validation states (reused *input states* but not old *task labels*). Model train cap **120 steps, batch16**, two consecutive 20/20 train and 4/4 validation checkpoints each 10 steps. **Heldout feedback only after all training**.

Compare: naive shared 626-param head; 626-param hard-partition seven-skill head; same-size five-skill hard partition which explicitly refuses stage6/7; learned and frozen bounded **3×42 =126 parameter** neural operator template pool that may select previously learned operators using **24 new current-task labels**; same operator pool with identically initialized but untrained source Transformer. An eighth prespecified NAND(source,bit2) challenges saturated 3-template capacity; refusal is expected, not scored as seven-skill error. **All supervision checks, source pretraining, parameter slots, total optimizer steps, loss of coverage, right-censored mastery, and unmastered/new/reused template statuses must be reported.**

## Predeclared gates / failure conditions
1. ≥4/5 sources 16/16 on heldout; all fingerprints unchanged; no earlier task-label replay.
2. Frozen neural pool builds three templates, reuses on stages4–7 with **zero new optimizer updates**, and all seven skills get **16/16 correct and covered**, in ≥4/5 seeds. Frozen templates retain earlier predictions.
3. Pool beats the naive shared head and seven-way partition on summed seven-skill correct predictions in ≥4/5 seeds. **Not an equal-input/architecture/control comparison**: the pool gets the task's operand bit.
4. Eighth NAND family refused at full template capacity; five-skill partition refuses stages6/7; count every false reuse, missed mastery and abstention.
5. No decreasing-cost breakthrough unless **all** source pretraining, 24 current-task selection labels, validation, optimizer steps, retained parameters and compute are counted. No new-family acquisition guarantee beyond a three-operator grammar.

**Development-only (not fresh):** 3 seeds, 7 skills: pool 336/336 answered correct, 470 target steps and three frozen operators; 7-way partition 265/336, 2170 steps; naive shared 200/336, 2100 steps; 5-way partition 197/240 answered, two skills withheld; random-source pool 0 covered at 2520 attempted steps. This is an engineered 64-state Boolean world, **not general semantic learning, full-repo CI, or certified Foundation V1**.

**Fresh command after this prereg GitHub commit is verified:** `PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.neural_capacity_reuse_study --phase fresh --output docs/research/NATIVE_CAPACITY_REUSE_V17_FRESH_RESULTS_2026-11-09.json`. After this point all source code and thresholds remain frozen; report every result and any failure. The same-seed rerun is a replay, not another independent replication.
