"""Future-facing source guards for agent tools and module coverage."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from scripts.ci_guard import validate_migration_history

ROOT = Path(__file__).resolve().parents[2]
KNOWN_UNTESTED_LEGACY_TOOLS = {
    "email": "legacy integration requires a private mail account",
    "final_answer": "thin framework adapter covered by Jarvis integration",
    "stocks": "legacy external quote integration; no deterministic fixture exists",
    "weather": "legacy external weather integration; no deterministic fixture exists",
}


def test_top_level_tools_have_a_test_or_documented_exception() -> None:
    tools = ROOT / "tools"
    tests = ROOT / "tests"
    for module in tools.glob("*.py"):
        if module.name == "__init__.py":
            continue
        assert (
            tests / f"test_{module.stem}.py"
        ).exists() or module.stem in KNOWN_UNTESTED_LEGACY_TOOLS


def test_top_level_python_packages_have_a_test_directory() -> None:
    for package in ROOT.iterdir():
        if not package.is_dir() or not (package / "__init__.py").exists():
            continue
        assert package.name in {"tests", "tools"} or (ROOT / "tests" / package.name).is_dir(), (
            f"Add a tests/{package.name}/ directory for the {package.name} package"
        )


def test_smolagents_tools_have_typed_signatures_and_argument_docs() -> None:
    path = ROOT / "edith" / "tools" / "memory_tools.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    exposed = [
        node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            (isinstance(decorator, ast.Name) and decorator.id == "tool")
            or (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Name)
                and decorator.func.id == "tool"
            )
            for decorator in node.decorator_list
        )
    ]
    assert exposed, "No @tool functions found; update this guard if tool registration changes."
    for function in exposed:
        parameters = [
            argument
            for argument in (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
            if argument.arg != "self"
        ]
        assert function.returns is not None, f"{function.name} needs a return annotation"
        assert all(argument.annotation is not None for argument in parameters), (
            f"{function.name} has an untyped argument"
        )
        docstring = ast.get_docstring(function) or ""
        assert not parameters or "Args:" in docstring, f"{function.name} needs an Args: section"


def test_schema_migration_changes_include_a_migration_test() -> None:
    import os
    import subprocess

    base = os.environ.get("GITHUB_BASE_REF")
    if not base:
        return
    result = subprocess.run(
        ["git", "diff", "--name-only", f"origin/{base}...HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    changed = set(result.stdout.splitlines())
    if "agents/edith/db/migrations.py" in changed:
        assert "agents/tests/edith/test_foundation.py" in changed, (
            "Schema migration changes require a migration test in test_foundation.py"
        )


def test_schema_guard_rejects_mutation_without_an_appended_migration() -> None:
    previous = ["CREATE TABLE sample(id INTEGER);"]
    with pytest.raises(ValueError, match="immutable"):
        validate_migration_history(
            previous,
            ["CREATE TABLE sample(id INTEGER, extra TEXT);"],
            {"agents/edith/db/migrations.py"},
        )
    with pytest.raises(ValueError, match="migration test"):
        validate_migration_history(
            previous,
            [*previous, "ALTER TABLE sample ADD COLUMN extra TEXT;"],
            {"agents/edith/db/migrations.py"},
        )
    validate_migration_history(
        previous,
        [*previous, "ALTER TABLE sample ADD COLUMN extra TEXT;"],
        {"agents/edith/db/migrations.py", "agents/tests/edith/test_foundation.py"},
    )
