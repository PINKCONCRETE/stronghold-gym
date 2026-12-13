"""Exercise CUDA library discovery independently of the runner's OS and GPU."""

import ctypes
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

from ash_rl import _nvrtc


def test_non_windows_never_probes_torch_dlls(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(name: str) -> None:
        pytest.fail(f"unexpected package lookup for {name}")

    monkeypatch.setattr(_nvrtc, "find_spec", unexpected)
    for system in ("linux", "darwin"):
        assert _nvrtc.bundled_compiler(platform=system) is None


def test_windows_requires_unambiguous_nvrtc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = ModuleSpec("torch", None, origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(_nvrtc, "find_spec", lambda name: spec)
    libraries = tmp_path / "lib"
    libraries.mkdir()
    assert _nvrtc.bundled_compiler(platform="win32") is None
    for toolkit in (12, 13):
        (libraries / f"nvrtc64_{toolkit}_0.dll").touch()

    def unexpected(path: str) -> None:
        pytest.fail(f"unexpected load from {path}")

    monkeypatch.setattr(ctypes, "CDLL", unexpected)
    assert _nvrtc.bundled_compiler(platform="win32") is None
