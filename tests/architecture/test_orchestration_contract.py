import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORCHESTRATION = ROOT / "src/mentra/orchestration"


def test_orchestration_is_a_real_registered_domain():
    import json

    registry = json.loads((ROOT / "architecture/modules.json").read_text(encoding="utf-8"))
    domain = registry["domains"]["orchestration"]
    assert domain["status"] == "active"
    assert domain["entry_module"] == "src/mentra/orchestration/runner.py"
    assert "runner.py" in domain["allowed_initial_py"]


def test_lower_level_domains_do_not_import_orchestration():
    source = ROOT / "src/mentra"
    for domain in ("teachers", "curriculum", "training", "evaluation", "artifacts", "modeling", "tokenization"):
        for path in (source / domain).glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                assert not any(name.startswith("mentra.orchestration") for name in names), path


def test_orchestration_imports_no_network_or_external_teacher_provider():
    forbidden = {"requests", "httpx", "urllib", "openai", "anthropic"}
    for path in ORCHESTRATION.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name.split(".")[0] in forbidden for name in names), path
