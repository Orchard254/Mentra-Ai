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

Experiment `scripts/novel_token_roles.py --scaffold` is running from the accepted
parent `98cec6c3…` under fixed ≥95% gates. Result to be recorded here.

## Decision rule

- Pass → promote with the recorded mechanism.
- Fail → the readout ceiling is confirmed for data/method changes; the exact
  token cannot be selected by the readout at inference. Record the negative.
  Any further fix would require a readout/copy mechanism change (training-policy
  or architecture), which is now owner-authorized but must still preserve lineage,
  retention tolerance and honest measurement.
