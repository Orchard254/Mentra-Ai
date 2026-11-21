# Byte-pair copy mechanism — read-only diagnosis (2026-11-21)

## The precise failure

On the best novel-token candidate (85% role_novel), the 36 residual failures are
**single byte-BPE token substitutions** in the copied agent noun. Token-level
trace at the answer position:

| Want | Tokens | Got | Failing position |
|---|---|---|---|
| moso | [m, os, o] | mono | pos1: target `os` **absent from top-5** (`on,n,as,es,ine`) |
| giro | [gir, o] | timo | pos0: target `gir` absent (`tim,ner,ge,dep,ut`) |
| kiti | [k, iti] | kako | pos1: target `iti` absent (`ak,ut,ina,ge,ud`) |
| bipe | [b, i, pe] | bire | pos2: target `pe` absent (`re,me,e.,be,te`) |

The correct byte-pair token is genuinely **not among the top-5 candidates**; a
frequent byte-pair wins. The first byte is often preserved — it is a single-byte
or byte-pair substitution toward a frequent completion.

## Discriminating the two hypotheses (read-only, n=36 failures)

| Measure | Correct token | Winning token | Meaning |
|---|---:|---:|---|
| mean `||e||` | 1.935 | 1.831 | correct embeddings are NOT under-trained (only 6/36 lower) |
| mean `cos(h, e)` | 0.168 | 0.241 | hidden state points toward the frequent winner |

**Verdict:** this is NOT an embedding-magnitude problem. At the copy position the
hidden state is better aligned with a frequent byte-pair than with the correct
rare one. The exact-token target is lost from the readout; the model defaults to
a prior. Same failure shape as all prior tasks, now at the byte-BPE level.

This also explains why three data-variation arms plateaued at 85–88%: they taught
the role→copy mapping but never forced the readout to select the *specific rare
byte token* at the decision position.

## Smallest mechanism change (training method, not architecture)

Scaffolded exact byte-pair completion (contract §113–125: worked example → faded
hint). TRAIN rows include partial-answer examples that reveal the first token of
the agent and require emitting the remaining exact byte sequence:

```
The megu chased the child. Who chased the child?\nThe me   ->  gu.
```

This directly trains the failing decision (select the rare byte token given its
prefix), while full-answer rows keep inference behaviour. The exam never uses
scaffolds. No new parameters, no tokenizer or architecture change.

Experiment `scripts/novel_token_roles.py --scaffold` ran from the accepted parent
`98cec6c3…` under fixed ≥95% gates. **Result: rejected.** `role_novel` = **0.8833**
(n=240), retention +0.296, all guards ≥95%, termination 1.0. The scaffolded
partial-answer method that directly trains the exact failing byte-pair decision
did not break the ~88% plateau (data arms were 85%/86%/88%). Ledger status
`rejected`; accepted student unchanged. Weights `29a97963…`,
`output/novel-token-scaffold/step-00003500.pt`.

**Attention-vs-readout (read-only, scaffold checkpoint, 92 success / 28 fail):**
attention mass from the answer position to the source agent tokens is HIGH and
nearly identical for successes and failures — layer 0: 0.060/0.047, layer 1:
0.311/0.297, layer 2: 0.123/0.094, layer 3: 0.619/0.562. So **attention locates
the source byte-pair in both cases**; the failure is exclusively in the output
pathway reading it into the tied head. Together with cos(h,e_correct)=0.168 <
cos(h,e_winner)=0.241, the bottleneck is localized to the final-state →
tied-head readout, not attention and not embeddings.

### Why the readout loses the copied token (first-principles)

For a tied-head transformer, `logits = h @ Eᵀ`, so token `t` wins iff `h·E[t]`
is largest. To COPY a source token, an attention head must read the source's
embedding as its **value** (`v = W_v·E[source]`) and write it into the residual
stream. But `W_v` is learned with no constraint that the written vector remain
in the head-readable basis `E`. So the copied identity can be present in the
residual stream yet *rotated* into a subspace the head cannot decode — attention
mass is high (0.62) while `cos(h, E[correct])` is low (0.168). This reconciles
the two measurements and localizes the defect precisely: not attention, not
embedding magnitude, but the final-state→head basis alignment.

The readout-alignment loss pulls `h` toward `E[target]` at supervised positions,
directly increasing `h·E[target]` — it teaches the residual stream to carry the
copied token in a head-readable basis. Because the head *is* the embedding, no
new parameters are needed. Control: the novel-token-roles arm used the SAME
composed-noun TRAIN data with λ=0 and reached 85%; the alignment arm uses λ=0.1
on identical data, isolating the loss as the cause of any gain.

**Conclusion:** the ceiling is not fixable by data variation OR by a training
method that targets the decision point. It is a readout-alignment limitation:
the final hidden state is not steered toward the correct token embedding.
Per the owner's full authorization, a minimal lineage-compatible fix is a
**readout-alignment auxiliary loss** (pull final hidden states toward correct
answer-token embeddings) — no new parameters, no architecture/tokenizer change.
Pre-registered in `READOUT_ALIGNMENT_PLAN.md`; not yet run. All four negative
data/method arms are preserved as evidence.

## Decision rule

- Pass → promote with the recorded mechanism.
- Fail → the readout ceiling is confirmed for data/method changes; the exact
  token cannot be selected by the readout at inference. Record the negative.
  Any further fix would require a readout/copy mechanism change (training-policy
  or architecture), which is now owner-authorized but must still preserve lineage,
  retention tolerance and honest measurement.
