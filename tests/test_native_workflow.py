"""Exercise rules auditing independently from a Rust build or network access."""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from scripts import native_workflow as wf


def test_audit_rejects_dev_drift_without_moving_the_submodule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frozen = wf.pin("season01")
    other = "0" * 40
    original_git = wf.git

    def check(root: Path, *args: str) -> str:
        if args[0] == "ls-remote":
            assert args[1:] == ("--exit-code", wf.REMOTE, wf.REF)
            return f"{other}\t{wf.REF}"
        return original_git(root, *args)

    monkeypatch.setattr(wf, "git", check)
    report = tmp_path / "audit.json"
    args = argparse.Namespace(command="audit", upstream=None, online=True, output=report)
    assert wf.run(args) == 1
    receipt = json.loads(report.read_text(encoding="utf8"))
    assert receipt["freshness"] == "update_required" and receipt["head"] == other
    assert receipt["whole_game"] is False and receipt["season01"] == frozen
    assert original_git(wf.FROZEN, "rev-parse", "HEAD") == frozen
    with pytest.raises(FileExistsError):
        wf.write(report, {})


def test_checkout_rejects_dirty_rules_and_wrong_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Expected protocol"):
        wf.verify(wf.FROZEN, "0" * 40)
    git = wf.git

    def dirty(root: Path, *args: str) -> str:
        if args[0] == "status":
            return " M server/data.js"
        return git(root, *args)

    monkeypatch.setattr(wf, "git", dirty)
    with pytest.raises(ValueError, match="Modified protocol rules"):
        wf.verify(wf.FROZEN, wf.pin("season01"))


def test_preview_requires_review_before_loading_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    def changed(path: Path | None, online: bool) -> dict[str, Any]:
        assert online
        return {"freshness": "update_required"}

    monkeypatch.setattr(wf, "audit", changed)
    args = argparse.Namespace(
        command="probe", track="preview", upstream=None, online=False, offline=False
    )
    with pytest.raises(ValueError, match="New upstream rules"):
        wf.run(args)
    with pytest.raises(ValueError, match="pending frame parity"):
        wf.require_scope("preview", "r2")
    with pytest.raises(ValueError, match="whole matches"):
        wf.require_scope("season01", "match")


def test_unknown_native_command_is_neither_a_loss_nor_a_js_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = pytest.importorskip("ash_battle_batch")

    def disallow(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A policy step tried to start another process")

    monkeypatch.setattr(subprocess, "run", disallow)
    invalid = {"t": "g.unknown"}
    result = wf.probe(native.NativeMatchOpening, lambda seat: lambda v: invalid, 97330, "prep")
    assert result["status"] == "blocked" and result["phase"] == "prep"
    assert result["pending"] == invalid and result["score"] is None
    assert not result["ready"] and not result["actions"]
    assert "unsupported native preparation" in result["reason"]


def test_preparation_ends_at_ready_with_no_score() -> None:
    native = pytest.importorskip("ash_battle_batch")
    policy = wf.load_policy(wf.ROOT / "examples/native_prep.py")
    result = wf.probe(native.NativeMatchOpening, policy, 97330, "prep")
    assert result["status"] == "prefix_pass" and result["score"] is None
    assert result["ready"] == [0, 1, 2, 3]
    assert [a["t"] for _, a in result["actions"]] == ["g.buy", "g.ready"] * 4
