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
# RC2 and RC3 receipts predate explicit command drafts. Each replay uses one
# exact pair for every seed, including receipt files from the original Open 32.
LEGACY_PINS = (
    (
        "1e710934f7574fa996f9d412178f8c30916812c8e130f7fa55a85d20047e664f",
        "4307070f5a848711aeb405664289340ed30bc7c6a2ccaf2cba108b7be4f52bf9",
    ),
    (
        "3c442f9cc95eafc16b020853e7790c9659b2ff350fb9ce1c859f67e6fcddec92",
        "8a7b716c0ee89d675bb8d7b679b60d00f9594dd36a375a448a6be6a401aa1a21",
    ),
)
PROTOCOL = "open32-team-v1"
OFFICIAL = "frozen256-team-s01-v1"
PANELS = {PROTOCOL: QUICK, OFFICIAL: FROZEN}
