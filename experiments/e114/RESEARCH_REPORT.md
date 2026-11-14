# E114 report — a neural help-request gate, safely conservative but less useful

**Study date:** 2026-11-14. Local CPU only, no paid service. Three independently saved frozen parent lineages (source seeds 1301, 1302, 1303). These are **E106 research surrogates**, not the official accepted Mentra student or original unavailable E105 checkpoint.

## Observation

E113 previously reused E112's word memory to fix two historical E109 reversal errors, but its confidence rule was hand tuned. E114 tested whether a **learned gate** can decide whether and when to use a memory suggestion, while preserving every old weight. This attempts a modest learned metacognitive skill, **not** open-ended reasoning or unrestricted self-improvement.

### Architecture and freezing

The already trained **149,039 parent parameters are immutable** and SHA256-fingerprinted before/after. Existing source encoder/word recognition, POS head, reversal pointer, instruction router, sentence cloze, and E112 word-memory weights/old predictions remain identical. A **1,250 trainable-parameter MLP** has two branches: help-request based on E109 output distributions, and accept/reject based on those distributions plus E112's candidate/confidence. The actual candidate-generation logic is fixed E113 one-position masking and confidence rules. New gate weights are saved separately in three ~10.5 KB checkpoints.

### Data integrity

- E112 bank: 114 already memorized word identities (including 14 old trouble words). Gate train: 64 bank identities, development: 24 bank identities, heldout exam: 26 bank identities. No overlap at the gate-word identity level; the **underlying E112 memory already knows all 114**.
- OOV train: 290 word identities; development: 105; exam: 127. These include one-edit **real-word near-misses** of the bank; e.g. `blanked` resembles memorized `blanket`. The E112 memory produces plausible but incorrect advice for many of them.
- Additional confirmation: repeats 26 familiar target identities with different perturbations; 322 OOV identities never used by the E114 gate (270 distinct real words plus 52 invented one-edit decoys). Confirmation is not a completely independent experiment: identities in its known portion repeat the first test, and the experimenter developed the protocol.
- E109 normally reverses correctly on nearly everything. Instead of claiming thousands of real reversal errors, E114 **deliberately injects one character selected from E109's distribution conditioned on not being the greedy character**. These controlled corruptions are explicitly labeled separately; natural greedy outputs have their own scorecard.
- Gate labels are supplied from whether a correction actually helps. The actual input-to-candidate function has no access to the gold answer; gold is only used to teach/score the new gate.
- Thresholds are selected on the development set with a predefined penalty for damaging correct responses and for calling the helper. The test and confirmation sets were not used for gate training or threshold selection. Historical E113 errors were known from earlier research.

## Results (three seeds pooled; same word types reused across seeds)

| Case | Original frozen E109 | New E114 learned gate | E113 fixed rule |
|---|---:|---:|---:|
| Heldout bank words; 1 induced error per augmented example | 79/468 | **382/468** | **457/468** |
| Second bank perturbation exam, *same* word identities | 78/312 | **259/312** | **306/312** |
| New OOV/near-bank first exam | 380/1,524 | **380/1,524** | 380/1,524 |
| Fresh confirmation OOV/near-bank decoys | 965/3,864 | **965/3,864** | **960/3,864** |
| Prior unmodified real+nonce E109 greedy exam | 796/810 | **796/810** | **798/810** |

On heldout bank words the new gate fixed **303** simulated errors, compared with **378** for E113. On the second bank perturbations it fixed **181**, versus E113 **228**. Both caused zero damage to originally correct bank-word answers. On separate confirmation OOV words, the new gate accepted **zero** memory proposals and damaged **zero** originally correct outputs. E113 made **5** damaging changes to correct outputs. However, the new gate still **missed both original actual reversal repairs**: seed1302 `eaasperation → exasperation`, seed1303 `eepensively → expensively`; E113 remains able to correct them.

Why induced OOV accuracy is ~25%: one original greedy item plus three explicitly corrupted variants per word. Since E112 can only output its closed known-word bank, there is **no general valid correction** for most novel words; an abstaining gate is preferable to guessing.

### Stronger controls

The full JSON reports include keeping E109 unchanged, always accepting E112, the fixed E113 confidence rule, and preferring E109's more probable character. The simple fixed rule clearly outperforms E114 on legitimate within-bank corrections; ordinary algorithmic Python reversal would achieve 100% on the underlying reversal task. No claims of algorithmic superiority are justified.

### Why it matters, and why it is not proof of solved catastrophic forgetting

E114 demonstrates that one new neural gate can be optimized without overwriting existing learned modules, and can discriminate some harmful memory suggestions. But its conservative decisions reduce the number of useful repairs. The original E113 hand-designed orchestration is **still better on the main objective**. Our preservation is accomplished by freezing weights; continual-learning generalization, selective plasticity and independent self-directed correction are **not solved**.

### Checks and reproducibility

- Local focused regression suite: **8 passed**, including actual optimizer updates, frozen state and old-output fingerprints, disjoint gate splits, gold-invisible memory suggestions, authentic saved gate reload and deliberate failure disclosure.
- Three full training/replay runs recorded in `results/seed_*/report.json`; full per-case test predictions present. Saved gates are 1,250 parameters, ~10,483 bytes per head.
- All inherited checkpoints and frozen source scripts are in the conversation ZIP. GitHub patch commits **source and evidence only**, no binary weights.
- Full official GitHub Actions/Academy CI not run or verified (owner-reported Actions credits exhausted).

**Decision: negative improvement result.** Keep E113 as the better repair demonstration. E114 is a research draft and must not be merged or promoted. A subsequent study needs naturally occurring trainable failure cases or a richer source of independent uncertainty evidence, plus an independently sealed exam.