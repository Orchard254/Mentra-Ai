# Role generalization and abstention — pre-registered

Status: **planned, not started**. Written before any candidate is trained.

## Evidence motivating this step

Read-only probe on `V2/comprehension/passages` (`3b4c1070…`):
- role question with trained nouns → correct;
- role question with new noun (`caterpillar`) → wrong (`cow`);
- capitalised (`Dog`) → wrong (`juma`);
- plural (`dogs`) → wrong (`dog`);
- new verb (`sprinted`) → correct;
- single-fact lookup with new noun/capital → correct.

So the weakness is specific to **role selection** over unfamiliar surface forms,
not fact lookup. Two-fact verification also failed (53%) for the same binding
reason. This lesson tests whether a wider training pool and surface variants can
fix it without any architecture change.

## Goal

1. **Role generalization:** agent identification from word order using held-out
   nouns and held-out combinations, including capitalised and plural forms.
2. **Abstention:** when a question's subject is not present in the passage, the
   correct answer is `I do not know.` instead of a guessed participant.

## Acceptance criteria (fixed before training)

| Check | Bar |
|---|---:|
| Role questions on held-out nouns and unseen combinations | >= 95% exact match |
| Abstention on absent subjects | >= 95% exact match |
| All existing exams (passages, verify, facts, construction, paragraph, transformations, word classes, roles, greetings, cue-free, G1–G4) | each >= 95% |
| Retention | inside +0.40 (pathway scope) |
| Native update, full budget, exact parent lineage | required |

## Method constraints

- Start from the accepted parent read from the ledger (`V2/comprehension/verify`,
  `cb0ab895…`); never hardcode it.
- Same architecture, frozen tokenizer, no larger/external model, no teacher.
- Deterministic local labels; train/held-out **words** disjoint where the
  generalization claim is about words; train/held-out combinations disjoint.
- Rehearse all accepted skills plus early letter rows. Fresh AdamW, steps and LR
  written to `plan.json` before the run. Isolated output directory; failures
  are preserved and the accepted student is protected.

## Honest scope

This tests broader word-form coverage, not open-vocabulary understanding.
If held-out nouns still fail, the limit is architectural/representational and
must be recorded rather than solved by widening the bar.

## Outcome (2026-11-20)

- **Combined arm failed** (role variants + abstention together): role
  generalization 38.3%, verify 36.7%, construction 61.7% — rejected.
- **Isolated abstention arm accepted:** `V2/comprehension/role-generalization`,
  weights `b684813c…`, abstention **100%** on 60 held-out-word cases; verify
  100%, facts/construction/paragraph/transformations/word classes/roles 100%,
  passages 95%, greetings 97.5%, cue-free 99.2%, G1–G4 100/100/97.4/100;
  retention +0.101 inside +0.40.

**What is NOT proven:** role selection with held-out nouns/capitalisation/plurals.
The accepted arm's "role_generalization" exam contains abstention cases only;
the original role-variant arm failed and was not promoted. The transfer-probe
limitations (new noun → wrong participant; capital/plural → wrong form) remain
open and are recorded as unresolved, not fixed by this lesson.

**Boundary observed live:** `The cat chased the mat. Who chased the cow?`
(familiar words, absent subject) still returned `The cat.` instead of
`I do not know.` — abstention is reliable for held-out-word cases in the exam
distribution but not for every familiar-word combination.

### Isolated role-transfer arms (2026-11-20)

- **Wider-pool role arm** (3,000 role rows, mixed plain/capital/plural, no
  abstention): held-out-noun exam **28.3%** — rejected.
- Per-form breakdown of that arm: agent capitalised **0/36**, plain **20/41**,
  plural **14/40**. So plain and plural agents partially transfer; capitalised
  agents do not.
- **Capital-only arm** (all agents capitalised throughout training): held-out
  capitalised exam **0%** — rejected. Even exclusive training on capitalised
  agents does not produce transfer to unseen capitalised words.

**Conclusion:** the capitalised-agent failure is **representational**, not a
coverage problem. This is the first measured evidence that meets the adjudication's
trigger for considering role-binding/representation research — but no architecture
change is authorized here, so the limit is recorded and the accepted student is
unchanged.

### Checkpoint recovery incident (disclosed)

While launching the role arm I deleted `output/role-generalization`, which held
the accepted abstention checkpoint. The file was reproduced **bit-identically**
from its parent by deterministic re-run: reproduced SHA `cacd3aa5…` matched the
ledger's recorded hash, the ledger record was restored from backup, and the file
was returned to its recorded path. `accepted()` verification passed afterwards.
No weights or lineage were altered.

### Lowercase-only arm — curriculum hypothesis closed (2026-11-20)

With 184 nouns (100 train / 20 held-out), lowercase plain agents only and 5,000
steps: role exam **30.8%** on held-out nouns, retention **+0.477** (over the
+0.40 budget) — rejected. Combined with the mixed-form (28.3%) and capital-only
(0%) arms, three curriculum variants at different pools, step counts and surface
forms all failed below 31%. The remaining role-selection gap is therefore
**representational/coordination-level**, not a data-coverage issue.

## Next experiment — read-only representation probe (pre-registered, not started)

Purpose: decide whether the agent identity is already encoded in the accepted
student's hidden states but not read out, or whether the representation lacks
the information. This is a *read-only* diagnostic on the accepted checkpoint —
no source, checkpoint, config or ledger change.

- Build role examples on trained nouns and held-out nouns (disjoint, same schema
  as this lesson's exam).
- At each of the 4 layers, capture the final-token hidden state for every
  example. Fit a small linear probe on **trained nouns only** to predict the
  agent token; evaluate on **held-out nouns**.
- Also measure layer-wise linear separability of agent identity and of the
  agent-vs-patient distinction (role reversal).
- Decision rule:
  - Probe generalises to held-out nouns → information exists; readout is the
    bottleneck → propose the smallest readout/coordination change for owner
    authorization.
  - Probe fails on held-out nouns → representation lacks reusable role features
    → propose the smallest role-binding mechanism for owner authorization.
- Controls: probe on shuffled labels; probe at earlier layers; no exam data in
  any gradient update that touches the model (the probe is trained separately).
- Stop after the probe and its report. Do not implement any mechanism without
  explicit owner authorization, since architecture changes are owner-controlled.
