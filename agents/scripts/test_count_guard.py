"""Ensure a pull request does not unexpectedly remove collected pytest cases."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]


def collected_count(root: Path) -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=root / "agents",
        check=True,
        capture_output=True,
        text=True,
    )
    return sum("::" in line for line in result.stdout.splitlines())


def main() -> int:
    base = os.environ.get("GITHUB_BASE_REF")
    if not base:
        print("Test-count comparison skipped outside a pull request.")
        return 0
    ref = f"origin/{base}"
    archive = subprocess.run(
        ["git", "archive", "--format=tar", ref],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    with tempfile.TemporaryDirectory(prefix="pytest-base-") as temporary:
        base_root = Path(temporary)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as source:
            members = source.getmembers()
            for member in members:
                target = PurePosixPath(member.name)
                if (
                    target.is_absolute()
                    or ".." in target.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise RuntimeError("Base archive contains an unsafe path")
            source.extractall(base_root, members=members)
        baseline = collected_count(base_root)
    current = collected_count(REPO_ROOT)
    print(f"Collected pytest cases: base={baseline}, current={current}")
    if current < baseline:
        print("Collected test count dropped below the base branch.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
