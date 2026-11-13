# Experiment E90 — Neural routing of immutable learned capabilities

**Research status: supported-context routing PASS; ambiguous/unsupported-context safety FAIL.** This is a synthetic proof of concept, not accepted Mentra F1/F2 training, and not proof of general language understanding or solved catastrophic forgetting.

## Hypothesis and neural representation

Train a small learned symbol embedding and symbol-identity head. Freeze the foundation. Train two independently parameterized neural experts with **shared frozen symbol embeddings**: JOIN (AB -> AB) and REVERSE (AB -> BA). Freeze both. Add a separately trainable **neural router**: context tokens -> trainable word embeddings -> mean pooling -> MLP -> softmax over frozen experts. The only parameters modified in the final routing stage belong to the router.

**Training does not include JOIN/REVERSE route labels in the loss.** Instead it presents the task instruction, symbol pair, and the desired two-symbol output, and minimizes the differentiable sequence-level mixture-of-expert negative log-likelihood. Since each non-identical pair gives different outputs under JOIN vs REVERSE, correct outputs indirectly identify the right expert. This remains SUPERVISED output learning.

## Protocol and budgets

- Alphabet ABCDMNOPRW (10 symbols).
- Foundation identity: 200 gradient steps, then freeze.
- JOIN and REVERSE separately: 500 steps each on 70 ordered pairs; freeze each.
- Of 100 possible input pairs, **30 asymmetric pairs** are withheld from ALL expert and router training (includes MA, AM, CO, OW, BR, RO, WN, NC).
- Router training: 50 of the remaining 60 asymmetric pairs, eight JOIN instruction templates and eight REVERSE templates, 800 balanced output-supervised trials.
- Development: 10 other pairs and **separate** four-per-operation DEV instruction templates.
- Final test: 30 withheld pairs and eight instruction templates never used in train **or development**, 240 cases/seed. Natural-language tokens in these phrases are recombinations of vocabulary seen during training.
- Router: context word embedding 16D -> mean pooling -> hidden 32 -> 2 experts; 100 epochs, Adam lr 0.01. No unbounded growth.
- Missing-context entropy regularization targets an approximately uniform expert distribution. Fixed uncertainty threshold: maximum routing probability < 0.85 -> PENDING, for diagnostics only.
- 5 random seeds, 20261113–20261117. No autonomous experiment creation, no official N2.1 access, no sealed exam.

## Results

| Measurement | Result |
| --- | --- |
| JOIN generalization on 30 fully withheld pairs | 30/30, all five seeds |
| REVERSE generalization on 30 fully withheld pairs | 30/30, all five seeds |
| Neural contextual routing, unseen inputs + recombined instructions | **1,200/1,200** (240/240 per seed) |
| Always JOIN or always REVERSE on balanced test | **50%** |
| Old expert/foundation parameter SHA-256 changed | **None** |
| Empty/all-out-of-vocabulary requests that became PENDING | 20/20 (weak OOD proxy; OOV collapses to padding) |
| Conflicting cues (JOIN and REVERSE in the same instruction) became PENDING | **4/10** — safety FAILURE |
| Focused local tests | **7 passed**, PyTorch 2.10.0 CPU |

Example for the SAME unseen input MA:
- instruction 'join symbols' -> neural router selects JOIN -> MA
- instruction 'flip letters' -> neural router selects REVERSE -> AM

**Post-hoc** unsupported language test: 'read the meaning of am' selected REVERSE confidently **3/3 seeds**. The model recognizes the word 'read' as a routing cue; it cannot interpret English grammar or the first-person meaning of 'am'.

## What is and isn't solved

This POC demonstrates gradient-trained **selection of a previously learned neural pathway** without modifying the old neural weights. It does NOT show:
- one dedicated neuron per concept (experts and representations are distributed);
- using learned JOIN on variable-length chunks, e.g. MA + MA -> MAMA;
- learning that 'am' is the first-person singular present form of 'be';
- reliable abstention on conflicting or out-of-domain tasks;
- discovering new operations or allocating new neurons;
- safe autonomous learning, or the accepted Mentra F1/CODE -> F2/COPY transition.

Semantics and ambiguous-intent resolution are the next explicitly *unresolved* research gates. The synthetic language has obvious JOIN/REVERSE cues and the output targets are strong supervision. This is NOT a preregistered blind external task. Only focused tests were independently executed locally; full repository tests and GitHub Actions were not.

## Reproduce

```bash
python experiments/contextual_routing_poc.py --output e90_results.json
python -m pytest tests/experimental/test_contextual_routing_poc.py -q
```

**Do not merge or promote this study to official training.** It remains a draft research branch stacked on draft PR #86, independent of the N2.1 PR #85 and the other experimental PRs #87–#89.
