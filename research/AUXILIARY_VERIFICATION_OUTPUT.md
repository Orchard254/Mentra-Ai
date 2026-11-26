# Auxiliary binding implementation verification (local, 2026-11-26)

This records local execution evidence only. It is not a training result, learning claim,
or promotion.

## Commands

```powershell
python -m py_compile scripts/evaluate_auxiliary_candidates.py tests/unit/test_auxiliary_binding.py
python -m pytest -q tests/unit/test_auxiliary_binding.py tests/unit/test_documents.py
python scripts/run_auxiliary_smoke.py
```

## Results

- `py_compile`: exit `0`.
- `pytest`: `19 passed`.
- Smoke:
  - `correct training=True aux_windows=16 finite=True changed=True`
  - `random training=True aux_windows=16 finite=True changed=True`
  - `accepted_sha 9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`
  - `expected_sha 9595fb7f88a79612b161822d8bce402a0fb73b9b640a4557e65fca86e16e558c`
  - `accepted_sha_unchanged True`

No hosted CI job is claimed. The accepted checkpoint remains frozen.
