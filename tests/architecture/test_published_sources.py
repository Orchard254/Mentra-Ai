"""An ignored local module cannot stand in for a complete published package."""
import ast
import importlib
import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'src'


def tracked_python() -> list[Path]:
    paths = subprocess.check_output(['git', 'ls-files', 'src/mentra'], cwd=ROOT, text=True).splitlines()
    return [ROOT / path for path in paths if path.endswith('.py')]


def test_all_maintained_python_sources_are_tracked():
    actual = set((SOURCE / 'mentra').rglob('*.py'))
    tracked = set(tracked_python())
    assert actual == tracked, {'untracked_or_ignored': sorted(str(p.relative_to(ROOT)) for p in actual - tracked),
                               'missing': sorted(str(p.relative_to(ROOT)) for p in tracked - actual)}
    assert SOURCE / 'mentra/artifacts/language.py' in tracked


def test_runtime_imports_resolve_inside_this_checkout():
    for path in tracked_python():
        parts = path.relative_to(SOURCE).with_suffix('').parts
        if parts[-1] == '__main__':
            continue  # Executed as an entrypoint in the CLI smoke; importing it invokes argparse.
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve() == path.resolve(), (name, module.__file__)
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.ImportFrom):
                continue
            name = importlib.util.resolve_name('.' * node.level + (node.module or ''), package)
            if not name.startswith('mentra'):
                continue
            imported = importlib.import_module(name)
            for alias in node.names:
                if alias.name != '*' and not hasattr(imported, alias.name):
                    child = importlib.import_module(name + '.' + alias.name)
                    assert child is not None


def test_artifacts_ignore_rule_is_root_scoped():
    paths = ['src/mentra/artifacts/future_checkpoint_module.py', 'artifacts/local-checkpoint.json']
    result = subprocess.run(['git', 'check-ignore', '--no-index', '-z', '--stdin'],
                            input='\0'.join(paths) + '\0',
                            cwd=ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0
    # NUL-delimited output avoids git's quoting of CR on Windows checkouts with
    # core.autocrlf=true; this checks the rule, not the platform newline style.
    assert [path for path in result.stdout.split('\0') if path] == [paths[1]]
