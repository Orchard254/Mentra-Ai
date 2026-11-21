# Vocabulary generalization map (2026-11-21) — decisive read-only diagnostic

Status: **verified finding**. Read-only probe of the accepted student
`V2/comprehension/uncertainty-repair` (`98cec6c3…`). All novel vocabulary was
code-asserted disjoint from every TRAIN pool (explicit constants + all train.jsonl
word types + all datasets/output/scripts/docs text). Method: `exam()` greedy,
n=40 per condition. Novelty verified against a FORBIDDEN set built from 10 skill
scripts, 5,610 train word types, and 31,332 repo text types.

## Result table

| skill | known | novel | condition |
|---|---:|---:|---|
| agent role | 1.00 | **0.00** | novel answer noun |
| patient role | 1.00 | **0.00** | novel answer noun |
| transformations | 1.00 | **0.00** | novel answer noun |
| construction | 1.00 | **0.00** | novel answer noun |
| paragraph | 1.00 | **0.00** | novel answer noun |
| fact lookup (novel subject) | 1.00 | **1.00** | answer = taught purpose |
| fact lookup (novel purpose) | 1.00 | **0.00** | answer = novel purpose |
| two-fact verify | 1.00 | 0.60 | yes/no flips, not clean |
| abstention — answerable branch | 1.00 | **0.00** | novel answer noun |
| abstention — refusal branch | 1.00 | **0.85** | fixed phrase `I do not know.` |
| word classes | 1.00 | **0.975** (1.00 nonce) | answer = class label |
| greetings | 1.00 | **1.00** (0.975 nonce) | answer = fixed phrase |

## The finding (two readings, both stated)

**Strict reading — CONFIRMED with a precise mechanism.** Every skill whose answer
must *itself be an unseen token* collapses to 0.00 (agent, patient, transformations,
construction, paragraph, novel-purpose facts, answerable abstention). The failure
is always frequent-token argmax substitution — `narwhal→nurse`, `vik→baker`,
`salamander→girl`, `chameleon→bird`, `dyeing→communication` — or spurious
`I do not know.`; never the novel token.

**Blanket reading — FALSIFIED; there IS an existence proof.** Three-and-a-half skills
generalize to genuinely novel disjoint vocabulary:
- **word classes 0.975 (1.00 nonce-only)** — cleanest falsifier. Prompt
  `What kind of word is '<nonce>' in: The big <nonce> chased the <nonce2> quickly.`
  → `noun`, with `vik munta sorno kendo torni vexa lumi brazi tovi doli gorp zeph mibba`.
- **fact lookup with novel subject 1.00** — answer is a taught purpose.
- **greetings 1.00 (0.975 nonce)** — answer is a fixed phrase.
- **abstention refusal branch 0.85** — fixed phrase `I do not know.`

## THE CONDITION TO STUDY

**The student is not vocabulary-bound; it is OUTPUT-vocabulary-bound.** It can attend
to, bind, and reason over unseen tokens in context (novel subjects, novel names,
novel nouns classified purely by position). It cannot *emit* an unseen token under
greedy argmax. Generalization succeeds exactly when the required output is drawn
from a small heavily-trained CLOSED set — a class label, a fixed phrase, or a taught
answer copied from the passage. The frequent-token prior wins only when the target
token itself is novel.

This is the most precise statement of the central gap yet, and it unifies all the
byte-level findings: byte-decomposition, frequency-crossing, and the byte-pair
substitution errors are all attacks on the same emission bottleneck.

## Consequences for the plan
- The relational-transfer experiment must use a CLOSED-LABEL diagnostic: novel nouns
  as passage operands with answer = frequent label (`agent`/`noun`). That condition
  is already proven to work here (word classes 1.00 nonce) — so it is a control that
  confirms binding, not a test of emission. The novel-answer branch is the real test.
- The byte-decomposition experiment (running) directly targets the output-vocabulary
  bottleneck. Its result is now the pivotal one.
- Research direction 1 (distributed representations) is confirmed — unseen tokens ARE
  encoded and usable in context. Direction 6/8 (abstraction, availability) narrow to
  the emission pathway specifically.
- This corroborates the ledger's rejected novel-token arms — none were accepted.

## Reproduction
Novel vocab and exact prompts are in the agent's temp scripts under
`C:\Users\orcha\AppData\Local\Temp\opencode\`; the disjointness predicate and
per-skill exam builders should be committed alongside the relational-transfer
experiment. No checkpoints or ledger entries were changed by this probe.
