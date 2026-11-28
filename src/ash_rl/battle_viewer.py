"""Standalone offline HTML5 Canvas frame-by-frame battle animation viewer generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_TEMPLATE_PATH = Path(__file__).with_name("templates") / "battle_studio.html"


def render_battle_studio_html(trace: dict[str, Any]) -> str:
    """Render a self-contained offline HTML5 Canvas battle animation replay studio."""
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
    safe_payload = payload.replace("</", "<\\/")
    return template.replace("__TRACE_JSON__", safe_payload)


def write_battle_studio_html(trace: dict[str, Any], output_path: Path) -> Path:
    """Write the standalone HTML battle studio file to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_battle_studio_html(trace), encoding="utf-8")
    return output_path
