"""Enforce strict one-way architecture boundaries across stronghold-gym packages."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _imported_roots(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_ash_core_has_zero_internal_dependencies() -> None:
    for py_file in (SRC_ROOT / "ash_core").rglob("*.py"):
        roots = _imported_roots(py_file)
        assert not (roots & {"ash_data", "ash_sim", "ash_rl", "arknights_harness"}), (
            f"{py_file} violated ash_core boundary: {roots}"
        )


def test_ash_data_only_depends_on_ash_core() -> None:
    for py_file in (SRC_ROOT / "ash_data").rglob("*.py"):
        roots = _imported_roots(py_file)
        assert not (roots & {"ash_sim", "ash_rl", "arknights_harness"}), (
            f"{py_file} violated ash_data boundary: {roots}"
        )


def test_ash_sim_never_imports_rl_or_live_harness() -> None:
    for py_file in (SRC_ROOT / "ash_sim").rglob("*.py"):
        roots = _imported_roots(py_file)
        assert not (roots & {"ash_rl", "arknights_harness", "maa"}), (
            f"{py_file} violated ash_sim headless boundary: {roots}"
        )
