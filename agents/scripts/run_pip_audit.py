"""Run pip-audit while honoring only documented, expiring advisory exceptions."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "ci" / "pip_audit_allowlist.json"


def active_allowlist(today: date | None = None) -> dict[str, str]:
    """Return unexpired advisory IDs and their documented reasons."""
    current = today or date.today()
    entries = json.loads(ALLOWLIST.read_text(encoding="utf-8"))["allow"]
    active: dict[str, str] = {}
    for entry in entries:
        advisory_id = str(entry["id"])
        reason = str(entry["reason"]).strip()
        expires = date.fromisoformat(str(entry["expires"]))
        if not advisory_id or not reason:
            raise ValueError("Every vulnerability exception needs an ID and reason.")
        if (expires - current).days > 30:
            raise ValueError(f"Exception {advisory_id} exceeds the 30-day maximum.")
        if expires >= current:
            active[advisory_id] = reason
    return active


def run_audit() -> int:
    """Audit pinned dev requirements and fail on all unapproved advisories."""
    allowlist = active_allowlist()
    # Runs the pinned CI auditor against this repository's fixed requirements file.
    completed = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pip_audit",
            "-r",
            str(ROOT / "requirements-dev.txt"),
            "--format=json",
        ],
        capture_output=True,
        text=True,
    )
    try:
        decoded: Any = json.loads(completed.stdout or "{}")
        report: list[dict[str, Any]] = (
            decoded.get("dependencies", []) if isinstance(decoded, dict) else decoded
        )
    except json.JSONDecodeError:
        print("pip-audit did not return a valid report; audit failed.")
        return 1
    unapproved: list[tuple[str, str]] = []
    approved: set[str] = set()
    for package in report:
        for vulnerability in package.get("vulns", []):
            advisory_id = str(vulnerability.get("id", "unknown"))
            if advisory_id in allowlist:
                approved.add(advisory_id)
            else:
                unapproved.append((str(package.get("name", "unknown")), advisory_id))
    if completed.returncode and not report:
        print("pip-audit failed before producing a vulnerability report.")
        return 1
    for package, advisory_id in unapproved:
        print(f"Unapproved vulnerability: {package} ({advisory_id})")
    for advisory_id in sorted(approved):
        print(f"Temporarily allowlisted advisory: {advisory_id}")
    return 1 if unapproved else 0


if __name__ == "__main__":
    sys.exit(run_audit())
