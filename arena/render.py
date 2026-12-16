"""Rebuild the public site. Check Team 32 by replaying every game before writing."""

import json
from pathlib import Path

from panel import START
from tasks import capture
from team import verify

WEB = Path(__file__).parent / "web"
ENTRIES = {"scan": "顺序落位", "center": "中线部署"}


def summary(r):
    phases = {p["kind"]: p for p in r["phases"]}
    boss = phases.get("boss", {})
    final = phases.get("bossEnd", {})
    hidden = phases.get("hiddenEnd", {})
    wave = next((p for p in r["phases"] if p["round"] == 8), {})
    active = boss.get("active", [None] * 4)
    return dict(
        seed=r["seed"],
        win=r["victory"],
        reach=sum(n is not None for n in active),
        alive=sum(p["alive"] for p in r["seats"]),
        damage=final.get("damage", [0] * 4),
        hidden=bool(hidden.get("killed")),
        layers=boss.get("gate"),
        r8=sum(n or 0 for n in wave["active"]) if wave else None,
        ticks=final["seconds"] if r["victory"] else None,
        actions=len(r["actions"]),
    )


def write(tasks, results):
    panels = {
        d["id"]: d
        for f in sorted((WEB / "archive").glob("*.json"))
        for d in [json.loads(f.read_bytes())]
    }
    entries = []
    for key, name in ENTRIES.items():
        games = [summary(r) for r in results[key]]
        entries.append(
            dict(
                id=key,
                name=name,
                kind="四席同策略",
                note="从第 1 回合开始，四席各自独立决策。",
                games=games,
            )
        )
    panels["team32"] = dict(id="team32", entries=entries)
    first = results["scan"][0]
    data = dict(
        tasks=tasks, panels=panels, rules=first["rules"], encoding=first["encoding"], start=START
    )
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with (WEB / "board.js").open("w", encoding="utf-8", newline="\n") as f:
        print("window.BENCH = " + text.replace("<", "\\u003c") + ";", file=f)


if __name__ == "__main__":
    write(capture(), {key: verify(WEB / "results" / f"team-{key}.jsonl") for key in ENTRIES})
