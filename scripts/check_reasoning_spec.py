"""Check a local canonical DOCX against both repository references, without uploading it."""
import argparse
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docx", type=Path)
    args = parser.parse_args()
    actual = hashlib.sha256(args.docx.read_bytes()).hexdigest()
    source = ROOT / "src/mentra/evaluation/reasoning.py"
    expected, = [ast.literal_eval(node.value) for node in ast.parse(source.read_text(encoding="utf8")).body
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SPEC_SHA256"
                                                        for t in node.targets)]
    reference = ROOT / "docs/architecture/SIX_PHASE_REASONING_SPECIFICATION.md"
    if actual != expected or f"SHA-256 `{actual}`" not in reference.read_text(encoding="utf8"):
        raise SystemExit(f"Specification mismatch. DOCX {actual}, validator {expected}. Check the reference too.")
    print(f"DOCX, validator and reference match {actual}")


if __name__ == "__main__":
    main()
