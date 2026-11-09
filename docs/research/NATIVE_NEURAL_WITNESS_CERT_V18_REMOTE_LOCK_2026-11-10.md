# Mentra V18 — prospective neural witness certification lock (2026-11-10)

**Pre-fresh protocol committed to draft PR #26.** This experiment is additive and does not change V17's failed verdict, source checkpoints, historical results, Foundation gates or prior research. The complete locally tested implementation and detailed protocol are separately preserved as conversation artifacts; this remote document freezes their exact contents and all evaluation choices **before** any reserved seed is scored.

## Tested source locks (SHA-256 / Git blob SHA-1)

- \`mentra/neural_witness_certification.py\`: SHA256 \`8c4ccb49b5543c776096334154c0f0508b4a0a208b9eff920eb5de04c891559e\`, blob \`ed2cbcc89979c69369dc13da4f566ff065e22917\`.
- \`mentra/neural_witness_certification_study.py\`: SHA256 \`b8643b0790e293742948314faece0b533629d16215a004646ab2c6c5a9287d2e\`, blob \`968e469067725447b6e7233a63ab6bbc5d9eaccb\`.
- \`tests/test_neural_witness_certification.py\`: SHA256 \`31d274a88ef4657f03a34718c2708ba7940aee2b67a12828ff323f28910e5147\`, blob \`33a52363dd77b2fc3f1f593f4761396c09ba3b3d\`.
- 250/250 scoped local Python 3.13.5 / PyTorch 2.10.0+cpu tests passed *before* fresh evaluation (12 new V18 plus prior 238). Isolated research workspace, not complete original Mentra repo CI.
- Frozen V17 code was published into ordinary repository paths **as archival publication after V17 scoring**, with original Git blob hashes verified unchanged. This does NOT re-adjudicate its failed seven-skill/false-certification outcome.

## Prospective fixed protocol

- Development seeds **37101–37103** already inspected. Reserved seeds exactly **37201, 37202, 37203, 37204, 37205**. Never drop/reselect/tune based on their results. 5 seeds × 3 arms × 8 skill decisions = **120 arm-skill trials**.
- Genuine native PyTorch MentraLM source OR(bit0,bit1), trained 80 steps × batch32 = 2560 source supervised presentations per seed, then **frozen**. 64 finite six-bit states; 48 source-training states and **16 separate held-out** states. Each current task uses 20 training states, 4 validation states, 24 other allowed witness candidates, exactly disjoint from 16 held-out evaluation states. New task operand bit is explicitly provided.
- Seven later skills in order: XOR(source, bit2), AND(source, bit3), OR(source, bit4), XOR(source, bit5), AND(source, bit2), OR(source, bit3), XOR(source, bit4). Prespecified eighth **NAND(source, bit2)** challenges false reuse at full 3-template capacity.
- **Arms:** (1) original \`NeuralFamilyPool\` V17 train+validation-only, (2) \`WitnessCertifiedPool(policy='cells')\`, (3) same with \`policy='random'\`. Each arm has max three **42-parameter** neural expert templates, trained with cap120 steps per skill, batch16, AdamW 0.035, mastery at 20/20 train +4/4 validation for two consecutive 10-step checkpoints. No earlier task labels replayed.
- The guarded policies may request up to eight extra **current-task** witness labels per attempted skill, **only after selecting state IDs without seeing their answers**. Cells policy selects one state from each of four learned-source-sign × supplied operand-bit input pairs and four additional diverse contexts; if any input pair absent from available witness states, it abstains. Random policy picks eight candidate states using a seeded permutation, without cell stratification. These are not sealed held-out answers and are not independent truthful witnesses. Count every paid label and failed check, and compare realized costs honestly.
- A prior frozen operator is reused **only if it passes** both old train/validation requirements and all newly requested witness answers. A newly trained expert is frozen/published only after its own current-task witness audit passes. Otherwise reject, and retain the old source/experts unchanged.
- Source and existing expert fingerprints must remain unchanged; zero old task-label example rows replayed. Score held-out accuracy **and coverage** separately after all seven skills and the eighth trap. Count target train steps, minibatch label presentations, current-task witness labels, and stored parameter slots.

## Preregistered gates, limitations and development outcomes

1. All five seeds reported with no exclusions. An all-seven-skill-mastery claim requires **16/16 correct and covered for all seven skills** on at least **4/5 fresh seeds**.
2. Count erroneous eighth NAND certifications, wrong confident seven-skill predictions, failed/rejected certifications and abstentions. Deliberate regression trap: a wrong XOR expert can pass V17 train/validation for an OR target but fail the four-cell witness audit. Separate dishonest-witness test must remain visible: a coordinated false teacher can still certify wrong.
3. Claim active cell-selection superiority only if it improves full mastery or correct refusal relative to the random witness policy in ≥4/5 paired seeds with comparable realized label cost; report paired differences and sign uncertainty.
4. Do not claim zero forgetting in shared trainable weights or lower cumulative training cost unless all source training, new labels, extra witness checks, optimizer steps and parameter slots are included. This is **engineered two-input task structure**, no autonomous operator discovery, no general language semantics, and no real trusted physical experiment.

**Development only (not confirmation):** unchecked 260/272, cells 254/256, random 265/272 correctly answered across three development seeds, out of 336 possible per arm. All three had 2/3 full seven-skill chains; none falsely certified NAND in these development seeds. The stratified gate traded coverage for reduced errors; no demonstrated superiority. The synthetic wrong-XOR counterexample was rejected by cell witnesses; coordinated false witness labels still fooled the gate.

**Locked fresh command:** \`PYTHONPATH=. OMP_NUM_THREADS=2 python -m mentra.neural_witness_certification_study --phase fresh --output docs/research/NATIVE_NEURAL_WITNESS_CERT_V18_FRESH_RESULTS_2026-11-10.json\`. Do not change tested bytes after fresh scoring.
