"""Compatibility wrapper for the package command-line entry point."""

from ios_eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
