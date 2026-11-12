"""Read-only developer preflight for a fresh Mentra checkout.

Usage: python -m mentra.devcheck [--root REPOSITORY] [--report output/devcheck.json]

Checks *actual native model execution*, not model intelligence or scientific
mastery. No network calls, dataset downloads, training jobs or checkpoint loads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_FILES = (
    "mentra/model.py",
    "mentra/tokenizer.py",
    "mentra/train.py",
    "mentra/generate.py",
    "mentra/continual.py",
    "requirements.txt",
)
OPTIONAL_FILES = (
    "notebooks/Mentra_Colab_Native_Training.ipynb",
    "scripts/colab_arithmetic_pilot.py",
    "docs/PRODUCT_VISION.md",
    "docs/ADAPTIVE_CURRICULUM_STRATEGY.md",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_inventory(root: Path) -> dict:
    """Inventory known release paths without ever unpickling checkpoint data."""
    base = root / "checkpoints"
    official = base / "mentra-v0.3.pt"
    return {
        "checkpoint_directory_exists": base.is_dir(),
        "historical_official_v03_present": official.is_file(),
        "historical_official_v03_size_bytes": official.stat().st_size if official.is_file() else None,
        "historical_official_v03_note": (
            "Present, but NOT authenticated; compare its SHA-256 to a trusted external manifest before use."
            if official.is_file() else
            "Missing from this checkout (expected: binaries are gitignored); restore trusted external archive to reproduce historical weights. Scratch training remains possible."
        ),
    }


def native_gradient_smoke() -> dict:
    """One CPU forward/backward/update on authentic MentraLM; weights stay in RAM."""
    import torch
    from .model import MentraLM, ModelConfig

    cfg = ModelConfig(context_size=24, n_layers=1, n_heads=2, d_model=24)
    gen = torch.Generator(device="cpu").manual_seed(38241)
    tokens = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen)
    targets = torch.randint(0, cfg.vocab_size, (2, 12), generator=gen)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38241)
        model = MentraLM(cfg).to("cpu")
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=0.001)
    logits, loss = model(tokens, targets)
    if logits.shape != (2, 12, cfg.vocab_size):
        raise RuntimeError(f"unexpected native model logits: {tuple(logits.shape)}")
    if loss is None or not bool(torch.isfinite(loss).item()):
        raise RuntimeError("native model loss missing or non-finite")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    active_grads = sum(int(p.grad is not None and bool(torch.count_nonzero(p.grad).item())) for p in parameters)
    if active_grads == 0:
        raise RuntimeError("no native model parameters received a gradient")
    optimizer.step()
    updated = sum(int(not torch.equal(old, p.detach())) for old, p in zip(before, parameters))
    if updated == 0:
        raise RuntimeError("native parameter update had no effect")
    return {
        "status": "pass",
        "parameter_count": model.parameter_count(),
        "loss": round(float(loss.detach().item()), 6),
        "parameters_with_nonzero_gradient": active_grads,
        "parameters_changed_by_optimizer": updated,
        "device": "cpu",
        "what_it_proves": "A randomly initialized native model can execute one gradient update; NOT language or reasoning mastery.",
    }


def run_preflight(root: Path, *, run_smoke: bool = True) -> dict:
    root = root.resolve()
    failures: list[str] = []
    warnings: list[str] = []
    source: dict[str, dict] = {}
    for item in REQUIRED_FILES + OPTIONAL_FILES:
        path = root / item
        exists = path.is_file()
        source[item] = {"present": exists}
        if exists:
            source[item]["sha256"] = sha256_file(path)
        elif item in REQUIRED_FILES:
            failures.append(f"required source missing: {item}")
        else:
            warnings.append(f"optional project resource missing: {item}")

    notebook = root / OPTIONAL_FILES[0]
    if notebook.is_file():
        try:
            data = json.loads(notebook.read_text(encoding="utf-8"))
            if not isinstance(data.get("cells"), list) or data.get("nbformat") != 4:
                raise ValueError("not a supported nbformat 4 notebook")
        except (OSError, ValueError, TypeError) as exc:
            failures.append(f"Colab notebook invalid: {exc}")

    if sys.version_info < (3, 10):
        failures.append("Python 3.10+ required")

    torch_info: dict = {"installed": False}
    try:
        import torch
        torch_info = {"installed": True, "version": torch.__version__,
                      "cuda_available": bool(torch.cuda.is_available())}
    except (ImportError, OSError) as exc:
        failures.append(f"PyTorch unavailable: {exc}")

    result = {
        "schema": "mentra-development-preflight-v1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(root),
        "python": platform.python_version(),
        "torch": torch_info,
        "source_files": source,
        "artifacts": artifact_inventory(root),
        "native_model_smoke": {"status": "not_requested"},
        "failures": failures,
        "warnings": warnings,
    }
    if run_smoke and not failures:
        try:
            # Never report a green check for a different checkout than the
            # native model that Python has actually imported.
            from . import model as imported_model
            from . import tokenizer as imported_tokenizer
            for relative, module in (("mentra/model.py", imported_model),
                                     ("mentra/tokenizer.py", imported_tokenizer)):
                if sha256_file(root / relative) != sha256_file(Path(module.__file__).resolve()):
                    raise RuntimeError(f"imported {relative} differs from --root checkout")
            result["native_model_smoke"] = native_gradient_smoke()
        except Exception as exc:
            result["native_model_smoke"] = {"status": "fail", "error": str(exc)}
            failures.append(f"native model smoke failed: {exc}")

    if not result["artifacts"]["historical_official_v03_present"]:
        warnings.append("Historical V0.3 checkpoint unavailable; new from-scratch training is unaffected.")
    result["ready_for_new_scratch_training"] = not failures
    result["historical_checkpoint_reproduction_ready"] = (not failures and result["artifacts"]["historical_official_v03_present"])
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Mentra checkout root")
    ap.add_argument("--report", type=Path, help="Optional JSON report output (generated artifact, keep out of Git)")
    ap.add_argument("--no-smoke", action="store_true", help="Inspect source/environment without executing a neural update")
    args = ap.parse_args(argv)
    result = run_preflight(args.root, run_smoke=not args.no_smoke)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Mentra developer preflight: {'PASS' if result['ready_for_new_scratch_training'] else 'FAIL'}")
    print(f"Python: {result['python']}; PyTorch: {result['torch'].get('version','MISSING')}; "
          f"CUDA: {result['torch'].get('cuda_available', False)}")
    print(f"Native neural update: {result['native_model_smoke']['status']}")
    print(f"Historical V0.3 checkpoint present: {result['artifacts']['historical_official_v03_present']}")
    for item in result["failures"]:
        print(f"ERROR: {item}")
    for item in result["warnings"]:
        print(f"NOTE: {item}")
    if args.report:
        print(f"Report: {args.report}")
    return 0 if result["ready_for_new_scratch_training"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
