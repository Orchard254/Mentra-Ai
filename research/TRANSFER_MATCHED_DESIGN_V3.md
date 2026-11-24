# Matched-cost transfer — refined design (2026-11-25, supersedes V2)

Status: **pre-registered, owner-authorized (chose Colab GPU, but see cost correction).**

## Design flaw in V2 (Rule 3: choose the best design, not the biggest)
V2 matched cost by rebuilding Arm B's ENTIRE accumulated lineage (~11,900 steps, ~22h). That is
unnecessary and noisy: the two arms would differ in many lessons, not just the skill of interest.

## Clean design — common ancestor + ONE matched lesson
Both arms share history up to `5093732c…` (category relation) — IDENTICAL initial condition:
- **Arm A (useful prior):** `5093732c…` + the **two-hop lesson** (= `5921b1b0…`, already trained).
- **Arm B (control):** `5093732c…` + an **irrelevant-prior lesson** of IDENTICAL steps (2800),
  full rehearsal, optimizer schedule, yes/no format and answer vocabulary — but about unrelated
  content (context-fact verification on random subject/purpose pairs, NOT chains).
- Then BOTH learn the **same three-hop lesson** (identical data, steps, seeds 27182/16180/43219,
  frozen exam, fixed gates). Arm A's three-hop run already exists (`output/three-hop-v1/`).

This isolates the effect of the two-hop skill specifically: both arms had equal practice with yes/no
format; only Arm A learned chain structure. If Arm A acquires three-hop faster/better → transfer.

## Reviewer's clarification requirements — all met
- identical initial condition (both from 5093732c) ✓
- matched training budget (one 2800-step lesson each) ✓
- matched optimizer schedule ✓
- matched evaluation conditions (same three-hop lesson/exam/gates) ✓
- **critical control gate:** Arm B must pass a format probe (emits `yes.`/`no.`/`The {noun}.`
  correctly) before use — the earlier invalidated plan failed here.

## FIXED gates (unchanged)
- new skill sealed ≥0.95 with yes/no ≥0.95; held/broken ≥0.90; term 1.0.
- Arm A retention all prior ≥0.95; letter Δ≤+0.40.
- **Transfer:** Arm A reaches 95%-of-final in fewer steps than Arm B on ≥2/3 seeds, and/or higher
  held accuracy. No promotion.
- Cost: one irrelevant-prior lesson (2800 steps) + three-hop from control (2800) × 3 seeds ≈
  ~80 min CPU (minutes on Colab GPU). NOT ~22h. Report the correction honestly.
