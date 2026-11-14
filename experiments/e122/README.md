# E122 — Frozen multi-hop graph + learned stopping policy (research only)

**Question:** can a small trained neural head decide to CONTINUE a relationship chain, return an ANSWER at a supplied terminal marker, report a MISSING edge, or abstain for AMBIGUOUS competing next edges, with no target hop count given at runtime?

## Outcomes
- Frozen E119/E120/E121 research-lineage modules reused without optimizer updates.
- Newly trained `StopPolicy`: **2,980 parameters** per seed (1301,1302,1303); three checkpoints under `results/`.
- Main author-generated synthetic heldout: **3,761/3,780 (99.50%)**; fixed geometry and symbolic baselines each **3,780/3,780**.
- Independent fresh random-number seeds/stress: 24-node x 6-hop and 96-node x 10-hop graphs, **647/648**; random untrained gate **72/648**, missing terminal feature **432/648**, missing relation features **216/648**, strong hand-coded threshold **648/648**.
- On the **main** 3,780 trials: ANSWER 1,246/1,260; MISSING 1,255/1,260; AMBIGUOUS 1,260/1,260.

## Run locally

From the parent directory containing sibling `mentra_e119`, `mentra_e120`, `mentra_e121`, `mentra_e122` directories:

```bash
python -m pip install torch numpy pytest
cd mentra_e122
python e122_predict.py --mode answer --depth 5 --nodes 24 --graph-seed 7822 --parent-seed 1301
python e122_predict.py --mode missing --depth 6 --nodes 48 --parent-seed 1302
python e122_predict.py --mode ambiguous --depth 8 --nodes 48 --parent-seed 1303
python -m pytest -q test_e122_unknown_stop.py
python e122_controls.py
python e122_unknown_stop.py
```

For inherited regression tests, from the extracted archive **root**:

```bash
PYTHONPATH="$PWD/mentra_e119:$PWD/mentra_e120:$PWD/mentra_e121:$PWD/mentra_e122" python -m pytest -q \
  mentra_e119/test_e119_relations.py mentra_e120/test_e120_learned_join.py \
  mentra_e121/test_e121_multihop.py mentra_e122/test_e122_unknown_stop.py
```

## Architecture boundaries
- The **outer loop is written in Python**, not learned. Maximum 12 iterations.
- An explicit terminal flag and locally stored requested relationship type are provided. The model has deliberately comparison-friendly features from frozen E121 row scoring and cosine similarity. Gold intermediate trace actions are used as E122 supervision.
- A simple threshold rule and an exact graph join achieve **100%**; this is evidence for learning a narrow policy in a synthetic environment, not general autonomous relational reasoning.
- Synthetic node identifiers beyond the frozen root are random 48-dimensional vectors; these are not real previously unseen vocabulary.
- Original E105 accepted Academy student is missing; E106–E122 form a **separate experimental surrogate lineage**. GitHub PR is draft only. No official student weights or `main` have been modified.

See `TASK.md`, `RESEARCH_REPORT.md`, `results/summary.json`, `results/controls.json`, `TEST.log`, and `COMBINED_TEST.log` for exact assumptions and negative evidence.