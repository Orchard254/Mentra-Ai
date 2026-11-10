# Mentra engineering workflow

1. Run experiments, training, and debugging locally; GitHub Actions must not be treated as the source of learning results.
2. Keep experiment hypotheses, seed policies, teacher data, optimizer budgets, and evaluation gates recorded before measuring any claimed fresh result.
3. Preserve failed controls, accounting of teacher queries and CPU work, and tested binary-checkpoint hashes.
4. Commit validated, reviewable source and tests to a research branch; keep large, temporary logs and model binaries in separately retained evidence packages, with checksums.
5. Never call an exploratory development result a breakthrough, nor claim forward transfer without matching scratch baselines and total cost accounting.
6. Do not merge research into the default branch until the original Foundation V1 goals have been replicated on reserved fresh evaluations.
