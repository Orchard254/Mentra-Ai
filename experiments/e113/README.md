# E113 — Cross-skill repair from previously learned frozen weights

Research artifact for `Orchard254/Mentra-Ai`. **No new model training or parameters are introduced**. E113 composes three experimental skills: E110 structured instruction routing, E109 neural reversal, and E112 familiar-word neural mask recovery. The complete E106→E112 experimental checkpoint lineage is included for reproduction, but **the original E105 and an accepted Academy checkpoint are unavailable**.

## Run the actual saved model (CPU)

From the extracted ZIP root:

```bash
cd mentra_e113
python -m pytest -q test_e113_cross_skill.py
python e113_predict.py REVERSE noitarepsaxe --seed 1302
python e113_predict.py COPY noitarepsaxe --seed 1302
python e113_predict.py REVERSE ylevisnepxe --seed 1303
```

All calls load the actual saved checkpoint files, verify old lineage fingerprints, and keep previous modules read-only. For the full expensive exploratory re-evaluation use `python e113_cross_skill_repair.py --output report_rerun.json`. For the faster fresh-word repeat use `python e113_confirmation.py` (overwrites **only** E113's confirmation JSON, not any model weight).

The resulting `output` is a composed answer, not a weight update to E109. E113's acceptance rules are explicitly coded: use a frozen E112 mask memory suggestion if one proposed single-letter substitution is unique, agrees with all visible letters and both confidence gates accept; otherwise return E109's output unchanged.

**Results:** 403/405 → 405/405 on earlier E109 real word exams; 393/405 nonce unchanged; 807/810 first new real words unchanged; 809/810 distinct second set unchanged. Original ungated false corrections are retained in `report.json`. An equivalently gated conventional dictionary performs just as well and plain Python reversal is perfect. The confidence rule was tuned after examining errors; no sealed final confirmation of general repair ability.

**Scope:** Only lowercase A–Z, length 4–12, closed 114-word bank, one-position substitutions, two structured instructions. No free-form natural language, syntax repair, POS/cloze remediation, or E105/Academy qualification. Read `RESEARCH_REPORT.md` and `TASK.md` before interpreting scores.