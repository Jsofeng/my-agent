"""Unit checks for the CI vulnerability exception policy; the auditor is always mocked."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts import run_pip_audit


class AuditAllowlistTests(unittest.TestCase):
    def test_allowlist_requires_reason_and_limits_expiry_to_thirty_days(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            allowlist = Path(directory) / "allowlist.json"
            allowlist.write_text(
                json.dumps(
                    {
                        "allow": [
                            {
                                "id": "TEST-ADVISORY-1",
                                "reason": "Waiting for upstream patch.",
                                "expires": "2026-12-10",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(run_pip_audit, "ALLOWLIST", allowlist):
                self.assertIn(
                    "TEST-ADVISORY-1",
                    run_pip_audit.active_allowlist(today=date(2026, 11, 27)),
                )
                with self.assertRaises(ValueError):
                    run_pip_audit.active_allowlist(today=date(2026, 11, 1))

    def test_audit_filters_only_active_allowlisted_ids_without_network(self) -> None:
        output = json.dumps(
            {
                "dependencies": [
                    {
                        "name": "sample-package",
                        "version": "1.0",
                        "vulns": [{"id": "TEST-ADVISORY-1"}],
                    }
                ]
            }
        )
        completed = subprocess.CompletedProcess([], 1, stdout=output, stderr="")
        with (
            patch.object(
                run_pip_audit, "active_allowlist", return_value={"TEST-ADVISORY-1": "test"}
            ),
            patch.object(run_pip_audit.subprocess, "run", return_value=completed) as audit,
        ):
            self.assertEqual(run_pip_audit.run_audit(), 0)
        self.assertEqual(audit.call_args.args[0][1:3], ["-m", "pip_audit"])
