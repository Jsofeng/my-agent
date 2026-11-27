"""Fail if private memory or credential files are tracked by Git."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

FORBIDDEN_NAMES = {
    ".env",
    "credentials.json",
    "token.json",
    "token.js",
}
FORBIDDEN_SUFFIXES = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".faiss")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]


def migration_list(source: str) -> list[str]:
    """Extract the ordered SQL migration tuple without importing application code."""
    module = ast.parse(source)
    for node in module.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "MIGRATIONS"
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
                return list(value)
    raise ValueError("Could not find the literal MIGRATIONS tuple.")


def validate_migration_history(
    previous: list[str], current: list[str], changed_paths: set[str]
) -> None:
    """Require append-only schema changes and a test in the same PR."""
    if len(current) < len(previous) or current[: len(previous)] != previous:
        raise ValueError("Existing SQL migrations are immutable; append a new migration instead.")
    if (
        len(current) > len(previous)
        and "agents/tests/edith/test_foundation.py" not in changed_paths
    ):
        raise ValueError("A new migration requires an updated migration test.")


def check_migration_history() -> None:
    """Compare the PR migration list with its target branch, when running in CI."""
    base = os.environ.get("GITHUB_BASE_REF")
    if not base:
        return
    previous_source = subprocess.run(
        ["git", "show", f"origin/{base}:agents/edith/db/migrations.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    changed_files = subprocess.run(
        ["git", "diff", "--name-only", f"origin/{base}...HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    validate_migration_history(
        migration_list(previous_source),
        migration_list((PROJECT_ROOT / "edith/db/migrations.py").read_text(encoding="utf-8")),
        set(changed_files.splitlines()),
    )


def tracked_private_paths() -> list[str]:
    """Return tracked paths by name only; never open file contents."""
    # `git` is the fixed executable; no caller-controlled command or arguments are accepted.
    result = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        capture_output=True,
        check=True,
        text=False,
    )
    paths = [path.decode("utf-8", errors="replace") for path in result.stdout.split(b"\0")]
    return [
        path
        for path in paths
        if path
        and (
            path.split("/")[-1] in FORBIDDEN_NAMES
            or path.startswith("agents/data/")
            or path.startswith("data/")
            or path.lower().endswith(FORBIDDEN_SUFFIXES)
        )
    ]


def main() -> int:
    paths = tracked_private_paths()
    if paths:
        print("Forbidden private data paths are tracked:")
        print("\n".join(paths))
        return 1
    try:
        check_migration_history()
    except Exception as exc:
        print(f"SQLite migration guard failed ({type(exc).__name__}).")
        return 1
    print("No tracked memory databases, FAISS indexes, or credential paths found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
