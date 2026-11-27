"""Fail if private memory or credential files are tracked by Git."""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN_NAMES = {
    ".env",
    "credentials.json",
    "token.json",
    "token.js",
}
FORBIDDEN_SUFFIXES = (".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3", ".faiss")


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
    print("No tracked memory databases, FAISS indexes, or credential paths found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
