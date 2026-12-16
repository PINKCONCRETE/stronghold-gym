"""Published seed panels for the four-seat referee and offline leaderboard."""

import hashlib
import json
from pathlib import Path

from panel import GAMES, START

ROOT = Path(__file__).resolve().parent
QUICK = tuple(range(START, START + GAMES))
FROZEN = tuple(json.loads((ROOT / "frozen256.json").read_text(encoding="utf-8")))
BONDS = json.loads((ROOT / "bonds.json").read_text(encoding="utf-8"))
DIGEST = "3752f8566ca0ffe85493b910cd698bdde5aa163bb84d9fd5bb09a429535cb924"
if (
    len(FROZEN) != 256
    or len(set(FROZEN)) != 256
    or set(FROZEN).intersection(QUICK)
    or not all(type(s) is int and 0 < s < 2**31 for s in FROZEN)
    or hashlib.sha256(json.dumps(FROZEN, separators=(",", ":")).encode("ascii")).hexdigest()
    != DIGEST
):
    raise ValueError("The published Frozen 256 S01 seed panel changed")
PROTOCOL = "open32-team-v1"
OFFICIAL = "frozen256-team-s01-v1"
PANELS = {PROTOCOL: QUICK, OFFICIAL: FROZEN}
