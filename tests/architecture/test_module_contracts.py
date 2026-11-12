"""Machine-enforced boundaries for AI coding agents; changes require a deliberate ADR."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/mentra"
MANIFEST = ROOT / "architecture/modules.json"
DOMAINS = {
    "data", "tokenization", "modeling", "training", "evaluation", "curriculum",
    "teachers", "concepts", "memory", "artifacts", "inference", "interfaces",
    "orchestration", "observability", "governance", "infrastructure",
}


def test_exactly_sixteen_registered_directories_and_no_rogue_source():
    cfg = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert cfg["schema"] == "mentra.module-contracts.v1"
    assert set(cfg["domains"]) == DOMAINS
    actual = {p.name for p in SOURCE.iterdir() if p.is_dir() and p.name != "__pycache__"}
    assert actual == DOMAINS
    # One compatibility entry point, plus __init__/__main__ - never add flat modules.
    root_python = {p.name for p in SOURCE.glob("*.py")}
    assert root_python == {"__init__.py", "__main__.py", "cli.py"}


def test_every_domain_is_reserved_or_implemented_with_a_real_unit_test():
    cfg = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, domain in cfg["domains"].items():
        directory = SOURCE / name
        assert (directory / "README.md").is_file(), name
        assert domain["status"] in {"active", "reserved"}, name
        registered = domain["allowed_initial_py"]
        actual = {p.name for p in directory.glob("*.py")}
        if domain["status"] == "reserved":
            assert not registered and not actual, name  # Never fake implementations.
            assert not (ROOT / domain["test_module"]).exists(), name
        else:
            assert actual == {"__init__.py", *registered}, (name, actual)
            assert (ROOT / domain["entry_module"]).is_file(), name
            unit = ROOT / domain["test_module"]
            assert unit.is_file(), name
            parsed = ast.parse(unit.read_text(encoding="utf-8"))
            assert any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
                       for n in ast.walk(parsed)), name


def test_no_numbered_dated_task_named_or_temporary_python_files():
    forbidden = re.compile(r"(?:^|_)(?:new|final|temp|tmp|fix|experiment|agent|task)\d*(?:_|$)|(?:_v\d+|\d+)$")
    for file in SOURCE.rglob("*.py"):
        if "__pycache__" in file.parts:
            continue
        stem = file.stem
        assert re.fullmatch(r"[a-z][a-z0-9_]*", stem) or stem in ("__init__", "__main__")
        assert not forbidden.search(stem), file


def test_teacher_and_orchestrator_cannot_be_required_for_standalone_inference():
    inference = SOURCE / "inference/generate.py"
    code = ast.parse(inference.read_text(encoding="utf-8"))
    imported = [n.module or "" for n in ast.walk(code) if isinstance(n, ast.ImportFrom)]
    assert not any(name.endswith(("teachers", "orchestration")) or ".teachers." in name or ".orchestration." in name
                   for name in imported)
    assert "requests" not in inference.read_text(encoding="utf-8")


def test_original_neural_source_is_kept_identical_to_archived_blobs():
    # Git SHA-1 blob hash = SHA1("blob <bytes>\0" + content).
    import hashlib
    fixed = {
        "modeling/transformer.py": "ccd3fa1e626a4438bfa4b4417a3b61a0608731ed",
        "tokenization/byte.py": "064298cd83a4a005db1e4841ffebf7396ecea820",
    }
    for filename, expected in fixed.items():
        raw = (SOURCE / filename).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
        assert actual == expected, (filename, actual)


def test_source_modules_remain_focused_below_four_hundred_lines():
    # A deliberate ADR + registry amendment is required before raising this limit.
    for file in SOURCE.rglob("*.py"):
        count = len(file.read_text(encoding="utf-8").splitlines())
        assert count <= 400, f"{file.relative_to(ROOT)} has {count} lines; split by responsibility"


def test_lower_layers_do_not_import_orchestration_or_external_teachers():
    for domain in ("modeling", "tokenization", "data", "training", "evaluation", "artifacts", "inference"):
        for file in (SOURCE / domain).glob("*.py"):
            nodes = ast.walk(ast.parse(file.read_text(encoding="utf-8")))
            for node in nodes:
                if isinstance(node, ast.ImportFrom):
                    source = node.module or ""
                    assert "teachers" not in source and "orchestration" not in source, (file, source)
                if isinstance(node, ast.Import):
                    for item in node.names:
                        assert not item.name.startswith(("mentra.teachers", "mentra.orchestration"))
