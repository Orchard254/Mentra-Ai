# Current accepted checkpoint — canonical resolution

**Current as of 2026-12-02 on `main`.** This document is a convenience note. **Runtime truth remains `output/academy/ledger/accepted.json`, verified by `src/mentra/curriculum/planner.py accepted()`.** If any other doc, research note, script, or memory disagrees about **current accepted identity**, follow this order: current instructions → `accepted.json` + `accepted()` verification → current source → historical notes. Do not silently pick a stale fact; name the conflict.

## Canonical current accepted model

- **Branch / HEAD checked:** `main`, `0d00a8d49bd640bd0dd6784370755e3533892816`
- **Checkpoint path:** `C:\PROJECT\Mentra-Ai\output\character-cvc-assembly-v1\seed-42\step-00000720.pt` (exists; user-confirmed)
- **Ledger:** `output/academy/ledger/accepted.json`; git-clean and equal to committed `git HEAD`
- **Schema:** `mentra-v2-development-acceptance`
- **Status:** `accepted_development`
- **weights_sha256:** `cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`
- **checkpoint_sha256:** `3269dfed82b7f762ba0c4914f41f9f193fbbc6f91d889b26ad5c632b83a29248`
- **ledger digest:** `ddb8de8a0125ffe699413c71e0cda8c349abebc263681fb99b217ebc13bbefdb`
- **lesson_id:** `V1/character-pilot` (historical name inside a V2 schema; not V1 activation)
- **profile / architecture:** `foundation`, vocabulary `4096`, `n_layers=4`, `d_model=256`, **4,458,752** parameters
- **scope:** `development continuation only; not V1/F2/K0 or sentence mastery`
- **review:** `owner-authorized self-review, not independent confirmation`
- **policy:** `max_loss_increase=0.25`, `min_new_improvement=0.0`
- **loading:** `torch.load(..., weights_only=True)`, strict schema, `weights_sha256` match, `restore_model`; trained binaries are outside Git
- **no promotion / no silent reset:** accepted checkpoint and ledger are not overwritten; future promotion only through `record_decision()` with `parent=accepted()`, retention checks, immutable hashes, explicit owner scope; no new lineage without explicit owner direction

## Verification command

```bash
python -c "from mentra.curriculum.planner import accepted; from mentra.artifacts.language import load, restore_model; r=accepted(r'output/academy/ledger'); print(r); s=load(r['checkpoint'], expected_sha256=r['checkpoint_sha256']); print(s['weights_sha256']==r['weights_sha256'], restore_model(s).parameter_count())"
```

Expected key results: `accepted()` exits 0; `schema/digest/checkpoint_sha256` verified; `weights_sha256=cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4`; `checkpoint exists`; `True 4458752`.

## Conflict resolution

- **Accepted ledger wins** over docs, research, scripts, CogniGraph memories, and chat. `accepted()` reads only `accepted.json`, not `accepted.chain1.json`.
- **V2 only active track.** `AGENTS.md` owner decision 2026-11-15 + README + `docs/product/LEARNING_CONTRACT.md` supersede stale V1-primary memories/docs. `lesson_id=V1/character-pilot` is historical, not V1 activation.
- **Current accepted ≠ historical accepted.** Stale historical claims are not current accepted. Preserve historical evidence; don't rewrite past verdicts.
  - `docs/product/LEARNING_CONTRACT.md` historical 2026-11-23 Option A wording said `V2/comprehension/uncertainty-repair` `98cec6c3…`; corrected current-accepted pointer added; historical Option A preserved.
  - `research/V2_RESEARCH_STATUS.md` stale `98cec6c3…` / `c91a3c2d…` accepted notes; corrected current accepted + ledger-authoritative note; history preserved.
  - `output/academy/ledger/accepted.chain1.json` references `output\academy\lessons\k2\step-00002000.pt` `d9c78aa8…`; checkpoint not present; `accepted()` ignores this file; not current accepted. Not edited here.
  - `research` history mentions `98cec6c3`, `c91a3c2d`, `5921b1b0`, `5093732c`, `651ad51b`, `61a22a20`, `2365c1ca`, `98bb69ad`, `6341029d`; historical, not current accepted.
  - historical lesson scripts may pin a **required original parent** for reproducibility; that does **not** change current accepted identity. Such scripts are not evidence that current accepted is that parent; don't blanket rewrite them.
  - pre-existing untracked `research/current_checkpoint_compose_eval.json` says `character-case-convert-full-v1` `651ad51b…`; it is **not current accepted**, is left untouched, and is not committed with this docs update. Other pre-existing untracked work is also left untouched. Current accepted wins.
- **No output ledger edit:** this docs update does not touch `output/academy/ledger/accepted.json`, `accepted.chain1.json`, accepted checkpoints, candidates, research verdicts, or archived evidence.

## What “resolved” means

There is **one current accepted identity** after verification. Other facts can remain true **only as historical, superseded, stale, lesson-specific-parent, or negative evidence**; they are not silently treated as current accepted. If a historical experiment used another parent, record that parent separately; don't rewrite it to match current accepted.
