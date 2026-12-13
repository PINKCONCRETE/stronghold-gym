"""Source-level porting estimate for the pinned release. Use --list for file membership."""
import argparse
import re
from collections import Counter
from pathlib import Path

OPS = (Path(__file__).resolve().parents[2] / "third_party/stronghold-protocol/server/sim"
       / "content/kits/ops")

# Retained per-unit state, timers, unit lifetime, or repeated event subscriptions.
STATE = re.compile(
    r"\.(?:mem|trait|after|every|onTick|schedule|spawn\w*|summon\w*|redeploy\w*)\b"
    r"|\b(?:onTick|whileTrue|aura|tileAura|summonToken|installFunnelPrune|spAura)\b"
    r"|\bnew\s+(?:Map|Set|WeakMap)\b"
)
CALLBACK = re.compile(
    r"\.on\s*\(|\b(?:on[A-Z]\w*|afterAttack|beforeAttack|dmgMul|canAttack|"
    r"canTarget|chance|forEachTarget|priorityFn)\b"
)
# Data projection helpers and declarative factories used in numeric-only candidates.
NUMERIC_HELPERS = {
    "num", "talentBb", "skillBbOf", "statBuff", "batMod", "descOf", "gridOf", "kitSkills",
    "posDur", "statSkill", "altSkills", "kit", "talent", "talentMod", "baseKit", "scale",
    "statMods", "skillAt",
}


def classify(source: str) -> str:
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    if STATE.search(code) or len(set(re.findall(r"\.on\(\s*['\"]([^'\"]+)", code))) >= 3:
        return "stateful"
    imports = re.findall(r"import\s*\{([^}]+)\}", code)
    helpers = {v.strip() for group in imports for v in group.split(",") if v.strip()}
    if helpers <= NUMERIC_HELPERS and not CALLBACK.search(code):
        return "numeric"
    return "hook_or_helper"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    counts = Counter()
    for path in sorted(OPS.glob("*.js")):
        group = classify(path.read_text(encoding="utf-8"))
        counts[group] += 1
        if args.list:
            print(group, path.name)
    print(dict(counts))
