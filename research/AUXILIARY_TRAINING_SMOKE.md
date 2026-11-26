# Tiny auxiliary training smoke (not a training verdict)

This records only a three-step isolated trainer execution smoke. It is not a learning result, seed result, or promotion.

## Command

```powershell
python scripts/run_auxiliary_smoke.py
```

## Expected execution evidence

- `python -m py_compile scripts/auxiliary_binding_trainer.py scripts/run_auxiliary_smoke.py tests/unit/test_auxiliary_binding.py` returns `0`.
- `python -m pytest -q tests/unit/test_auxiliary_binding.py tests/unit/test_documents.py` passes.
- `python scripts/run_auxiliary_smoke.py` executes `correct` and `random` arms without errors.
- The smoke prints `finite=True`, `changed=True`, and `accepted_sha_unchanged=True`.
- Accepted checkpoint SHA remains `9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`.
