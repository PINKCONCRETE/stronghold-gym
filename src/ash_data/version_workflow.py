"""Reproducible Stronghold-Protocol version upgrade & audit workflow helpers."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ash_core.config import DEFAULT_GAME_VERSION
from ash_data.diff import diff_ir, render_diff_markdown
from ash_data.stronghold_loader import load_stronghold_protocol_dir

_PROFILE_TEMPLATE = """// Auto-generated Stronghold-Protocol build profile for {version_id}.
// Place at: third_party/stronghold-protocol/tools/versions/{slug}.mjs
// Then register `{version_id}` in third_party/stronghold-protocol/shared/versions.js
// and run:
//   node tools/build-data.mjs --version {version_id}
//   uv run ash-data audit-version --version {version_id} --base-version {base_version}

export default Object.freeze({{
  id: '{version_id}',
  season: '{season}',
  section: Object.freeze(['AUTOCHESS', '{season}', '{subversion}']),
  source: '{source}',
  layout: '{layout}',
  pins: Object.freeze({{
    default: '{source_sha}',
  }}),
  adapters: Object.freeze([]),
  research: 'docs/research/versions/{slug}/',
  tables: Object.freeze({{
    stock: null,
    shopDraft: null,
    tacticDraft: null,
    bountyDrafts: null,
  }}),
  config: Object.freeze({{
    hiddenCore: Object.freeze({{ single: 350, multi: 1200 }}),
    bans: Object.freeze({{
      FUNNY: {{ core: 0, addon: 2 }},
      FAST: {{ core: 0, addon: 2 }},
      NORMAL: {{ core: 5, addon: 5 }},
      HARD: {{ core: 5, addon: 5 }},
      ABYSS: {{ core: 5, addon: 5 }},
      TRAINING: {{ core: 0, addon: 0 }},
    }}),
    rules: Object.freeze({{ equipHand: true, bondDraw: 'regulation' }}),
  }}),
  expect: Object.freeze({{
    bonds: 26,
    bands: 61,
    visibleNonDiy: 141,
    triggerDeviations: 'present',
    maxMB: 8,
  }}),
}});
"""


@dataclass(frozen=True)
class VersionAuditSummary:
    """Combined IR diff + Stronghold-Protocol bb-audit & kit-coverage audit output."""

    base_version: str
    target_version: str
    ir_diff_markdown: str
    bb_audit_findings: int | None
    bb_unknown_triggers: int | None
    bb_version_only_keys: int | None
    kit_covered_skills: int | None
    kit_total_skills: int | None
    markdown_report: str


def version_slug(version_id: str) -> str:
    """Convert an official version ID like 'act3autochess@V3_2' to a filesystem slug."""
    return version_id.replace("@", "-").lower()


def resolve_sp_version_dir(sp_root: Path, version_id: str) -> Path:
    """Resolve the compiled data directory for a version inside Stronghold-Protocol."""
    if version_id == "act2autochess":
        return sp_root / "data"
    return sp_root / "data" / "versions" / version_slug(version_id)


def render_version_profile_scaffold(
    *,
    version_id: str,
    season: str,
    subversion: str,
    source_sha: str,
    source: str = "kengxxiao",
    layout: str = "regulation",
    base_version: str = DEFAULT_GAME_VERSION,
) -> str:
    """Generate a Stronghold-Protocol build profile .mjs file for a future game version."""
    slug = version_slug(version_id)
    return _PROFILE_TEMPLATE.format(
        version_id=version_id,
        slug=slug,
        season=season,
        subversion=subversion,
        source=source,
        layout=layout,
        source_sha=source_sha,
        base_version=base_version,
    )


def _run_node_json(sp_root: Path, args: list[str]) -> Any | None:
    node_exe = shutil.which("node")
    if node_exe is None:
        return None
    # Redirect stdout to a regular temp file rather than a 64 KiB pipe: Node.js scripts that
    # call `process.exit(...)` immediately after `console.log` truncate pipe output on Linux,
    # whereas regular-file stdout writes are synchronous across Linux, macOS, and Windows.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stdout_f:
        subprocess.run(
            [node_exe, *args],
            cwd=sp_root,
            stdout=stdout_f,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
        stdout_f.seek(0)
        raw_out = stdout_f.read().strip()
    return json.loads(raw_out)


def audit_stronghold_version(
    *,
    sp_root: Path,
    target_version: str,
    base_version: str = "act2autochess",
    run_node_tools: bool = True,
) -> VersionAuditSummary:
    """Run full version-upgrade audit combining IR diff, bb-audit.mjs, and kit-coverage.mjs."""
    base_dir = resolve_sp_version_dir(sp_root, base_version)
    target_dir = resolve_sp_version_dir(sp_root, target_version)

    base_ir = load_stronghold_protocol_dir(base_dir, game_version=base_version)
    target_ir = load_stronghold_protocol_dir(target_dir, game_version=target_version)
    diff_md = render_diff_markdown(diff_ir(base_ir, target_ir))

    bb_findings: int | None = None
    bb_triggers: int | None = None
    bb_only_keys: int | None = None
    kit_covered: int | None = None
    kit_total: int | None = None

    extra_sections: list[str] = []
    if run_node_tools:
        rel_target = target_dir.relative_to(sp_root).as_posix()
        rel_base = base_dir.relative_to(sp_root).as_posix()
        bb_json = _run_node_json(
            sp_root,
            ["tools/bb-audit.mjs", "--base", rel_base, "--data", rel_target, "--json"],
        )
        if isinstance(bb_json, list) and bb_json:
            row = bb_json[0]
            bb_findings = len(row.get("findings") or [])
            bb_triggers = len(row.get("unknownTriggerRules") or [])
            bb_only_keys = len(row.get("versionOnlyKeys") or [])
            extra_sections.extend(
                [
                    "## Upstream Blackboard Audit (`tools/bb-audit.mjs`)",
                    "",
                    f"- Missing/changed code-read fields: **{bb_findings}**",
                    f"- Unknown skill trigger rules: **{bb_triggers}**",
                    f"- Version-only buff/garrison keys needing review: **{bb_only_keys}**",
                    "",
                ]
            )

        # kit-coverage's CLI binds the default dataset at import and has no --version option.
        kit_json = _run_node_json(
            sp_root,
            [
                "--input-type=module",
                "-e",
                "import {getVersionData, setData} from './server/data.js';"
                "setData(getVersionData(process.argv[1], {log:{}}));"
                "const {kitCoverage} = await import('./tools/kit-coverage.mjs');"
                "console.log(JSON.stringify({summary:kitCoverage().summary}));",
                target_version,
            ],
        )
        if isinstance(kit_json, dict) and isinstance(kit_json.get("summary"), dict):
            s = kit_json["summary"]
            kit_covered = int(s.get("covered", 0))
            kit_total = int(s.get("skills", s.get("total", 0)))
            extra_sections.extend(
                [
                    "## Hand-Authored Skill Kit Coverage (`tools/kit-coverage.mjs`)",
                    "",
                    f"- Hand-authored skills: **{kit_covered} / {kit_total}** "
                    "(remaining skills automatically fall back to `genericKit` blackboard engine)",
                    "",
                ]
            )

    md = "\n".join([diff_md, "", *extra_sections]).strip() + "\n"
    return VersionAuditSummary(
        base_version=base_version,
        target_version=target_version,
        ir_diff_markdown=diff_md,
        bb_audit_findings=bb_findings,
        bb_unknown_triggers=bb_triggers,
        bb_version_only_keys=bb_only_keys,
        kit_covered_skills=kit_covered,
        kit_total_skills=kit_total,
        markdown_report=md,
    )
