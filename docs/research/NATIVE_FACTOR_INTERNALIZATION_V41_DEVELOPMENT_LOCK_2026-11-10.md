# Mentra V41 — development lock before fresh scoring (2026-11-10)

**Development only**, seeds 61101–61103. No reserved 61201–61205 seed has been run at time of this lock. The experiment/protocol, source and tests were committed and fetched back from GitHub, and their blobs matched exact locally executed bytes.

## Verified provenance

- `mentra/native_intervention_factors.py` Git blob: `f80c17a8bc971a841eee040618ee906492041ceb`
- `tests/test_native_intervention_factors.py` Git blob: `abb5dee43a1cf958afe095376cec67269c7b7d82`
- V41 preregistration Git blob: `e479c53070201e08b390a2b8b4b48629206d7e50`
- Original native `mentra/model.py` Git blob: `ccd3fa1e626a4438bfa4b4417a3b61a0608731ed`
- Local Python 3.13.5 / PyTorch 2.10.0+cpu. Command `python -m unittest discover -s tests -p 'test_native_intervention_factors.py' -v`: **15/15 PASS** (recorded in the local evidence archive). One pre-fresh test correction: voice intervention also swaps two noun tokens; an initial assertion incorrectly assumed only one token changed. Training code/hyperparameters and thresholds were not changed by that test repair.

## Development-only outcomes (3 native initialization seeds)

| Arm | Novel five task correct /1,920 | Full chains /3 | Previously correct old-source answers lost |
|---|---:|---:|---:|
| Separate pretrained native factor branch | **1,920** | **3** | **0** (source retained by freezing) |
| Sparse updates in original native | **1,920** | **3** | **167** |
| Frozen source, factor heads only | no complete factor states; 0/18 stages covered | 0 | 0 |
| Full native plasticity | **1,280**; 6 stages abstained | 2 | **155** |
| Scrambled intervention action IDs | no complete factor states; 0/18 stages covered | 0 | 0 |
| Native factor learner from scratch, no source pretraining | **1,920** | **3** | N/A |
| Symbolic graph reference | **1,920** | **3** | 0 |
| Privileged true-factor reference | **1,920** | **3** | 0 |

The native scratch result prevents any prior-source transfer claim. The native branch duplicates 8,232 original native model parameter values to preserve the old task; it does not maintain a single fixed-size plastically updated memory. All task readouts use full 16-state supervision with an engineered complete degree-4 basis, not out-of-support factor-combination reasoning. Sparse updates change old source outputs, and silent known-token 4/5 semantic reversal causes **all 1,152 affected development probes to be wrong** even when OOD token 31 is refused.

## Local complete development raw JSON SHA-256

- 61101: `714070c8830176e977f8739f86197e23a39984a14ca6633945fbe28baeeb9281`
- 61102: `380885910a843252bc18cc81c3f08b9fe95fbf6216ee3c104381aa116e3383a2`
- 61103: `9940d905c767865e0bca8569b8c6615d8998556e76ba84da91e47af81a7802b0`

No full original repository CI run, sealed external evaluation, new natural-language understanding, fixed-capacity continual learning, or learning-cost reduction is claimed. The precommitted V41 hard gates and seeds remain unchanged after inspecting development. **Keep PR #26 draft/unmerged.**
