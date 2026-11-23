# Pre-registered curriculum lesson: category relations and relational reasoning (2026-11-23)

Status: **Pre-registered, authorized under owner `/goal` mandate.**
Direct response to the user goal: *"I want Mentra to grow into a small neural network that can genuinely learn, understand, remember, and reason. It should build on what it already knows, discover new relationships, and apply its knowledge to things it has never encountered before."*

## 1. Background & Scientific Basis
As diagnosed in `research/TWO_HOP_PILOT_DIAGNOSIS.md`, the accepted student (`98cec6c31fe8...`) failed the two-hop reasoning pilot (scoring 0.083) not because of chaining mechanics, but because the **first-hop relation (`"is a"` / `"is a young"` category membership)** was never taught.
- On its trained relation (`"X is used for P"`), the student achieves **1.00** even on novel nonce entities.
- On `"X is a Y"` (one-hop category membership), the student achieves **0.00**.
- Therefore, the student cannot reason across relations it does not understand.
- This lesson provides the missing prerequisite: teaching the category membership relation so the student can discover, represent, and reason about taxonomical relations.

## 2. Capability Objectives
1. **Category Relation Verification:** The student must verify category statements (`"A is a B." -> "Is A a B?" -> "yes."` / `"Is A a C?" -> "no."`) on **unseen nonce entities** and **unseen templates**.
2. **Untrained Template Generalization:** At least 2 template variations must be withheld entirely from training and tested in the sealed exam.
3. **Prior-Skill Retention:** Zero regression on previously accepted capabilities (agent/patient roles, two-fact verification, abstention, context facts, letter retention).
4. **Relational Chaining Transfer (Two-Hop):** Evaluate whether mastering category membership transfers to multi-hop relational deduction (`A is a young B. B is a C. Is A a C?`), comparing against the 0.083 baseline.

## 3. Data Design & Separation
- **Entity Pools:**
  - Categories: Closed set of familiar animal/object types (`mammal`, `bird`, `reptile`, `fish`, `insect`, `tool`, `tree`, `plant`, `vehicle`, `garment`).
  - Nonce Entities: Generated pseudo-words (e.g. `dap`, `zog`, `blem`, `fip`, `kru`, `vop`, `trel`, `quim`, `yorp`, `plen`, `gask`, `snib`, `vond`, etc.) disjointly partitioned into:
    - `TRAIN_NONCE` (30 entities)
    - `DEV_NONCE` (15 entities)
    - `SEALED_NONCE` (20 entities)
  - Zero entity overlap across splits.
- **Templates:**
  - Form 0: `"{s} is a {c}."` / `"Is {s} a {c}?"`
  - Form 1: `"{s} is a young {c}."` / `"Is {s} a young {c}?"`
  - Form 2: `"{s} belongs to the {c} group."` / `"Does {s} belong to the {c} group?"`
  - Form 3 (Held-out): `"{s} is classified as a {c}."` / `"Is {s} classified as a {c}?"`
  - Form 4 (Held-out): `"{s} is a type of {c}."` / `"Is {s} a type of {c}?"`
- **Balanced Yes/No:**
  - 50% true category claims (`yes.`), 50% false category claims with incorrect category distractors (`no.`).
  - Answer prefix is empty; student outputs `yes.` or `no.` under greedy argmax.

## 4. Fixed Evaluation Gates (pre-registered)
To be eligible for acceptance into the lineage:
| Metric | Threshold |
|---|---|
| Category relation sealed exam (held-out nonce words) | Accuracy ≥ 0.95 AND yes-recall ≥ 0.95 AND no-recall ≥ 0.95 |
| Category relation held-out template exam | Accuracy ≥ 0.90 |
| Termination rate on all exams | 1.000 |
| Prior-skill retention: Agent roles | Accuracy ≥ 0.95 |
| Prior-skill retention: Patient roles | Accuracy ≥ 0.95 |
| Prior-skill retention: Two-fact verification | Accuracy ≥ 0.95 |
| Prior-skill retention: Abstention | Accuracy ≥ 0.95 |
| Prior-skill retention: Context facts | Accuracy ≥ 0.95 |
| Letter retention loss delta | ≤ +0.40 |
| Seed robustness | Passes on ≥ 2 of 3 training seeds |
| Lineage integrity | Continues from parent SHA `98cec6c31fe8...` |

## 5. Controls
- **Constant Predictor Control:** Constant `yes.` and constant `no.` must fail via opposing class recall = 0.0.
- **Unseen Nonce Control:** Training rows must not contain any nonce entity from the sealed exam.
- **Two-Hop Downstream Probe:** Evaluated on the 200-item balanced two-hop chaining benchmark to measure transfer headroom without training on two-hop chains.
