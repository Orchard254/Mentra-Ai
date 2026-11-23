# Copy scratch test — harness bug found and corrected (2026-11-23)

## First run INVALIDATED
The first execution of `copy_scratch.py` produced all-zero scores (baseline and all 3 copy seeds:
held_exact 0.0, held_tf ~0.17) and generations that repeated token 3 (DOCSEP). This was a
**harness bug, not a model result**. Diagnosed as an incorrect next-token target shift:
- Wrong: `t = [PAD] + full[1:]` ⇒ target[i] = full[i] (predict the current token — identity copy).
- Effect: the model learned echo-current-token; at generation it emitted DOCSEP repeatedly.
- Corrected: `t = full[1:] + [PAD]` ⇒ target[i] = full[i+1]. Verified alignment: after the
  DOCSEP separator the target is the first answer token s[0] (sanity check passed).

The corrected script was re-run (background). All numbers from the first run are void and must
not be used for the pre-registered bar decision in `COPY_SCRATCH_PLAN.md`.

## Discipline note
This is why the fixed bar is read only from the corrected `copy_scratch_out/results.json`. A
zero result from a broken harness would have wrongly "confirmed" Option A; falsifying the
harness first prevented a false negative. No verdict is recorded until the corrected run finishes.
