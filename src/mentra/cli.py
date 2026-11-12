"""Stable public CLI entry point; implementation lives in `mentra.interfaces`."""
from .interfaces.cli import main, parser

__all__ = ["main", "parser"]

if __name__ == "__main__":
    raise SystemExit(main())
