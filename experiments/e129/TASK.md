# Mentra E129 — Risk-aware copying evidence with explicit abstention

**Question:** Can a new neural calibration head reduce the severe E128 false-copying accusations in sparse, shifted data, without modifying any earlier learned weights? Does such calibration transfer to a *third* previously unused simulator, and does it beat strong statistical controls?

**Research status:** Complete local experiment. NOT a production change, official Academy model, verified external causal test or scientific proof of causal inference. All GitHub PRs remain draft unless separately reviewed.

## Protocol
1. Restore exact E128 model checkpoints (and full E106–E128 inherited lineages) for seeds 1301/1302/1303. Preserve old SHA256 hashes.
2. Before training, author `e129_sealed_world.py` and fix its SHA256 to `2337785cf5b7796b1fc41339e6fcd7059e20561c25f55c6cb940d79859da36fa`. It is *author-created*, not independently authored or externally sealed. Do not import this generator inside the training/calibration code.
3. In separately authored `e129_dev_world.py`, generate 7 modes of synthetic reporting networks. E129's new head is **supervised with true copying-edge labels** during TRAIN and DEV. Unlike E128, its training is **not label-free**.
4. Freeze all parent weights. Train 1,793-parameter E129 `EvidenceGate` using 350 AdamW updates/seed, select checkpoint by DEV BCE only. Independently fit **logistic-regression** baseline on exactly the same features/labels.
5. Choose method thresholds on DEV only, requiring **zero false claims on DEV `independent` and `broadcast` cases** and <=0.15% incorrect assertions among all DEV negative pairs. Save thresholds in model checkpoint.
6. Evaluate exactly once on a third code-distinct 260-event simulator: 90 new networks per mode × 8 modes × 3 seeds = **2,160 networks**, **43,200 possible directed links**. No retuning after seeing scores. Test original frozen E128, new E129, logistic regression, exact Bonferroni randomization and conjunction of learned+exact evidence.
7. Count true direct copying asserted, false accusations, missed copying, correct whole-network partitions and false-accusation networks in three no-copy regimes. A predicted non-edge is considered **ABSTENTION / not asserting**, never a causal claim of independence.
8. Check frozen older checkpoints and inherited regressions; archive authentic old files plus all E129 code, weights, decisions and results. Confirm reproducibility from clean extraction and open **draft** PR only.

## Safety target and honest status
The stricter conjunction makes far fewer unsupported claims, but recovers only 1,401/3,071 real edges (45.6%) and makes **16 false claims** in this synthetic shift. Among 810 no-copy networks it still makes a false claim on **2**. A simple logistic control recovers more true edges than the standalone neural calibrator at similar risk. **No zero-false-accusation or general-world attribution claim.**

## Tests
`pytest -q mentra_e119/test_e119_relations.py ... mentra_e129/test_e129_calibration.py` from archive root. Run `python mentra_e129/e129_predict.py --seed 1301 --mode no_copy --episode 17 --audit`.