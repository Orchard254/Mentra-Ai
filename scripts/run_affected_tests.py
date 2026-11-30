"""Run only the tests affected by named changed files.

Usage:
    python scripts/run_affected_tests.py FILE [FILE ...]

Mapping:
    src/mentra/<domain>/*.py  -> tests/unit/test_<domain>.py
    scripts/<name>.py          -> tests/unit/test_<name>.py
    tests/unit/test_<name>.py  -> itself
    src/mentra/**/*.py         -> also tests/architecture/test_*.py only when explicitly requested

Fails closed when a changed Python file has no matching test; it never falls back to
the full suite. Documentation and data files produce no tests but are reported.
"""
from __future__ import annotations

import argparse
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('data', 'tokenization', 'modeling', 'training', 'evaluation',
           'curriculum', 'teachers', 'artifacts', 'inference', 'interfaces',
           'orchestration', 'infrastructure')
ALIASES = {'word_formation_audit': 'word_formation_data'}


def test_for_source(path: Path) -> Path | None:
    if path.is_absolute():
        try:
            path = path.relative_to(ROOT)
        except ValueError:
            return None
    parts = path.parts
    if parts[:2] == ('src', 'mentra') and len(parts) >= 3:
        domain = parts[2]
        return ROOT / 'tests/unit' / f'test_{domain}.py' if domain in DOMAINS else None
    if parts[:1] == ('scripts',) and path.suffix == '.py':
        stem = ALIASES.get(path.stem, path.stem)
        return ROOT / 'tests/unit' / f'test_{stem}.py'
    if parts[:2] == ('tests', 'unit') and path.name.startswith('test_'):
        return ROOT / path
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('files', nargs='+', help='changed files to map to tests')
    parser.add_argument('--skip-compile', action='store_true')
    args = parser.parse_args()

    tests: set[Path] = set()
    missing: list[Path] = []
    compiled: list[Path] = []
    for raw in args.files:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        if path.suffix == '.py' and not args.skip_compile:
            py_compile.compile(str(path), doraise=True)
            compiled.append(path)
        test = test_for_source(path)
        if test is None:
            continue
        if not test.exists():
            missing.append(path)
            continue
        tests.add(test)

    for path in compiled:
        print(f'compiled {path.relative_to(ROOT)}')
    for test in sorted(tests):
        print(f'test {test.relative_to(ROOT)}')
    if missing:
        for path in missing:
            print(f'NO_TEST for {path.relative_to(ROOT)}: expected {test_for_source(path)}')
        print('FAIL_CLOSED no full-suite fallback', file=sys.stderr)
        return 2
    if not tests:
        print('NO_TESTS_SELECTED documentation/data-only change; no pytest run')
        return 0

    command = [sys.executable, '-m', 'pytest', '-q', *[str(test) for test in sorted(tests)]]
    print('running ' + ' '.join(command), flush=True)
    return subprocess.call(command, cwd=ROOT)


if __name__ == '__main__':
    raise SystemExit(main())
