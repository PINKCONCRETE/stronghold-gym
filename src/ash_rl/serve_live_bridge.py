"""HTTP/JSON inference bridge for the Stronghold live client."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import ValidationError

from ash_core import tactical_schema as tac
from ash_core.surrogate_schema import SURROGATE_LP_BINS
from ash_rl.live_observation import (
    Action,
    LivePosition,
    Move,
    encode_surrogate_batch,
    encode_tactical,
    missing_wire_fields,
    reposition_candidates,
)
from ash_rl.live_state import (
    LiveNameCatalog,
    RepositionRequest,
    SelectRequest,
    StrongholdState,
    hash_entity_id,
)
from ash_rl.surrogate import load_surrogate_from_checkpoint
from ash_rl.tactical_model import StrongholdTacticalPolicy, load_tactical_policy

__all__ = ["LiveBridgeEngine", "LiveNameCatalog", "create_bridge_server", "hash_entity_id", "main"]

_FALLBACK = "heuristic_fallback"
_MAX_BODY = 2 * 1024 * 1024
_ROUTES = {
    "/health": "GET",
    "/v1/predict_winrate": "POST",
    "/v1/select_action": "POST",
    "/v1/suggest_reposition": "POST",
}
_LOG = logging.getLogger(__name__)


def _heuristic_distribution(pos: LivePosition) -> NDArray[np.float64]:
    """Perfect-clear logistic model and censored geometric LP loss given a leak.

    Base coefficients fitted on 1,265 V3_1 simulated battles (surrogate collector
    seed 90421). A positional prior rewards central lane coverage and facing the spawn.
    The simulator caps losses per round, so the cap bin includes the remaining tail.
    """
    s = pos.state
    deployed = min(s.deployed, 12)
    quality = sum(
        (0.74 * (u.tier - 1) / 8 + 0.66 * u.is_golden / 4 + 0.64 * len(u.equipment_ids) / 8)
        * (u.hp_ratio if u.hp_ratio is not None else 1)
        for u, _ in pos.board
    )
    bonds = sum(min(6, n) for k, n in pos.bond_counts.items() if k)
    geometry = 0.0
    for u, entity in pos.board:
        if u.tile is None:
            continue
        y, x = divmod(u.tile, 9)
        front = 4 if entity.record.get("position") == "RANGED" else 5
        lane = 1 - abs(x - front) / 4 - abs(y - 1.5) / 3
        facing = {"right": 1, "left": -1}.get(u.direction or "", 0)
        geometry += (0.45 * lane + 0.25 * facing) * (1 + (u.tier - 1) / 6)
    logit = (
        2.83
        + 0.05 * math.log1p(deployed)
        + quality
        + geometry / math.sqrt(max(1, deployed))
        + 0.05 * bonds / 10
        + 0.05 * min(80, sum(pos.layers.values())) / 80
        + 1.86 * min(45, s.hp) / 45
        - 2.65 * math.log1p(min(30, s.round_index))
        + 2.54 * s.is_boss_round
    )
    perfect = (1 - 0.99 * math.exp(-deployed)) / (1 + math.exp(-logit))
    stop = 1 / (1 + math.exp(3.66 - 4.0 * perfect))
    cap = min(SURROGATE_LP_BINS - 1, pos.catalog.lp_cap)
    probs = np.zeros(SURROGATE_LP_BINS, dtype=np.float64)
    probs[0] = perfect
    probs[1:cap] = (1 - perfect) * stop * (1 - stop) ** np.arange(cap - 1)
    probs[cap] = (1 - perfect) * (1 - stop) ** (cap - 1)
    return probs


def _heuristic_actions(
    pos: LivePosition,
    moves: dict[int, Move],
    allow_noop: bool,
    top_k: int,
) -> list[tuple[Action, float]]:
    s = pos.state
    scored: list[tuple[Action, float]] = []
    occupied = {u.tile for u, _ in pos.board}
    for p, move in sorted(moves.items()):
        slot = move.slots[0] if move.slots else 0
        if move.action.kind == "buy_slot" and move.action.slot_index is not None:
            offer, entity = pos.shop[move.action.slot_index]
            if entity.kind == "equipment" or offer.is_equipment:
                score = 2.0 + 0.4 * entity.tier + bool(pos.units) - 0.7 * len(pos.items)
            else:
                copies = pos.copies[entity.canonical_id]
                pair = any(
                    i != move.action.slot_index
                    and other.canonical_id == entity.canonical_id
                    and entity.canonical_id
                    and offer.cost + other_offer.cost <= s.gold
                    for i, (other_offer, other) in pos.shop.items()
                )
                score = 3 + 0.45 * entity.tier + 2 * min(2, copies) + 2.5 * pair
                score += 0.2 * sum(
                    min(3, pos.bond_counts.get(b, 0)) for b in entity.record.get("bonds", [])
                )
        elif p == tac.TACTICAL_UPGRADE:
            score = 5.8 if s.gold >= s.upgrade_cost + 4 else 0.4
        elif p == tac.TACTICAL_REFRESH:
            score = 2.4 if s.gold >= 4 and s.remaining_seconds != 0 else 0.3
        elif tac.is_place_primary(p):
            slot = min(move.slots, key=lambda t: (t in occupied, abs(4 - t % 9), t))
            score = (
                6.0
                if p < tac.TACTICAL_PLACE_BASE + tac.TACTICAL_NUM_BENCH
                and (s.deployed < s.deploy_limit)
                else -2.0
            )
        elif tac.is_equip_primary(p):
            slot = max(
                move.slots, key=lambda u: (u >= tac.TACTICAL_NUM_BENCH, pos.units[u][0].tier)
            )
            score = 4.0
        elif p >= tac.TACTICAL_PICK_OPTION_BASE:
            score = 1.0
        else:
            score = {tac.TACTICAL_READY: 1.5, tac.TACTICAL_USE_COMMAND: 2.0}.get(p, -3.0)
        scored.append((pos.action(move, slot), score))
    if allow_noop or not scored:
        scored.append((Action("noop"), -1.0))
    scored.sort(key=lambda entry: -entry[1])
    weights = np.exp([score - scored[0][1] for _, score in scored])
    weights /= weights.sum()
    return [(action, float(weights[i])) for i, (action, _) in enumerate(scored[:top_k])]


def _policy_actions(
    model: StrongholdTacticalPolicy,
    obs: dict[str, torch.Tensor],
    pos: LivePosition,
    moves: dict[int, Move],
    top_k: int,
) -> tuple[list[tuple[Action, float]], float, float]:
    """Rank complete actions by P(primary) P(target | primary) P(facing | unit,tile)."""
    logits, coop, comp, _, ctx, tiles, units = model._primary_and_values(obs)
    if not moves:
        return [(Action("noop"), 1.0)], coop.item(), comp.item()
    device = logits.device
    primaries = sorted(moves)
    primary = torch.tensor(primaries, device=device)
    log_p = logits[0, primary].log_softmax(0)
    n = len(primaries)
    masks = {k: obs[k].expand(n, -1, -1) for k in ("place_tile_mask", "equip_target_mask")}
    tile_logits, equip_logits, selected, _, _ = model._secondary_logits(
        masks,
        ctx.expand(n, -1),
        tiles.expand(n, -1, -1),
        units.expand(n, -1, -1),
        primary,
    )

    # Construct indices only for legal pointers, so even a wide top-k cannot return padding.
    tuples: list[tuple[int, int, int]] = []
    scores: list[torch.Tensor] = []
    for i, p in enumerate(primaries):
        slots = moves[p].slots
        if tac.is_place_primary(p):
            slot_ids = torch.tensor(slots, device=device)
            log_tile = tile_logits[i, slot_ids].log_softmax(0)
            count = len(slots)
            dir_logits = model._dir_logits(
                ctx.expand(count, -1),
                tiles.expand(count, -1, -1),
                selected[i].expand(count, -1),
                slot_ids,
            )
            scores.append((log_p[i] + log_tile[:, None] + dir_logits.log_softmax(-1)).flatten())
            tuples.extend((p, t, d) for t in slots for d in range(tac.TACTICAL_NUM_DIRS))
        elif tac.is_equip_primary(p):
            scores.append(log_p[i] + equip_logits[i, list(slots)].log_softmax(0))
            tuples.extend((p, t, 0) for t in slots)
        else:
            scores.append(log_p[i : i + 1])
            tuples.append((p, 0, 0))
    joint = torch.cat(scores)
    indices = torch.argsort(joint, descending=True, stable=True)[:top_k]
    ranked: list[tuple[Action, float]] = []
    for idx, prob in zip(indices.tolist(), joint[indices].exp().tolist(), strict=True):
        p, slot, direction = tuples[idx]
        ranked.append((pos.action(moves[p], slot, direction), prob))
    return ranked, coop.item(), comp.item()


def _checkpoint_version(path: Path | None) -> str:
    if path is None:
        return _FALLBACK
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class LiveBridgeEngine:
    """Shared read-only models; observations and decision masks belong to each request."""

    def __init__(
        self,
        *,
        surrogate_checkpoint: Path | None = None,
        policy_checkpoint: Path | None = None,
        device: str | torch.device = "auto",
        top_k: int = 3,
        data_root: Path | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.top_k = top_k
        self.catalog = LiveNameCatalog(data_root)
        self.surrogate = (
            load_surrogate_from_checkpoint(surrogate_checkpoint, self.device).eval()
            if surrogate_checkpoint is not None
            else None
        )
        self.policy = (
            load_tactical_policy(policy_checkpoint, self.device).eval()
            if policy_checkpoint is not None
            else None
        )
        self.policy_version = _checkpoint_version(policy_checkpoint)
        self.surrogate_version = _checkpoint_version(surrogate_checkpoint)
        self.model_tag = self.surrogate.preset_name if self.surrogate else _FALLBACK

    def _log_decision(self, event: str, state: StrongholdState, action: Action | None) -> None:
        _LOG.info(
            "%s",
            json.dumps(
                {
                    "event": event,
                    "policy_version": self.policy_version,
                    "surrogate_version": self.surrogate_version,
                    "policy_fallback": (self.policy is None) if event == "select_action" else None,
                    "surrogate_fallback": self.surrogate is None,
                    "ocr_missing_fields": state.ocr_missing_fields,
                    "missing_wire_fields": missing_wire_fields(state),
                    "action": asdict(action) if action else None,
                }
            ),
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "ok": True,
            "surrogate_loaded": self.surrogate is not None,
            "policy_loaded": self.policy is not None,
            "model_tag": self.model_tag,
        }

    @torch.inference_mode()
    def _estimates(self, positions: list[LivePosition]) -> list[dict[str, Any]]:
        start = time.perf_counter()
        if self.surrogate is None:
            probs = np.stack([_heuristic_distribution(pos) for pos in positions])
            perfect = probs[:, 0]
        else:
            out = self.surrogate(encode_surrogate_batch(positions, self.device))
            probs = out["lp_probs"].double().cpu().numpy()
            probs /= probs.sum(axis=1, keepdims=True)
            # Use the same blended perfect-clear head as BattleSurrogatePredictor.
            perfect = 0.5 * (probs[:, 0] + out["perfect_logit"].sigmoid().cpu().numpy())
        expected = probs @ np.arange(SURROGATE_LP_BINS)
        p90 = (probs.cumsum(axis=1) < 0.9).sum(axis=1)
        latency = (time.perf_counter() - start) * 1000
        return [
            {
                "perfect_prob": float(perfect[i]),
                "expected_lp_loss": float(expected[i]),
                "p90_lp_loss": float(p90[i]),
                "lp_distribution": row.tolist(),
                "model_tag": self.model_tag,
                "latency_ms": latency,
            }
            for i, row in enumerate(probs)
        ]

    def suggest_reposition(
        self, state: StrongholdState | dict[str, Any], max_candidates: int = 256, top_k: int = 5
    ) -> dict[str, Any]:
        start = time.perf_counter()
        if not 1 <= max_candidates <= 512 or not 1 <= top_k <= 20:
            raise ValueError("max_candidates must be 1..512 and top_k must be 1..20")
        pos = LivePosition(StrongholdState.model_validate(state), self.catalog)
        candidates = list(islice(reposition_candidates(pos), max_candidates))
        baseline, *estimates = self._estimates(
            [pos, *(LivePosition(c.state, self.catalog) for c in candidates)]
        )
        ranked = sorted(
            zip(candidates, estimates, strict=True),
            key=lambda pair: (-pair[1]["perfect_prob"], pair[1]["expected_lp_loss"]),
        )
        self._log_decision("suggest_reposition", pos.state, ranked[0][0].action if ranked else None)
        return {
            "baseline": baseline,
            "candidates_evaluated": len(candidates),
            "suggestions": [
                {
                    "action": asdict(c.action),
                    "description": c.description,
                    "winrate": est,
                    "delta_perfect_prob": est["perfect_prob"] - baseline["perfect_prob"],
                    "delta_expected_lp_loss": est["expected_lp_loss"]
                    - baseline["expected_lp_loss"],
                }
                for c, est in ranked[:top_k]
            ],
            "latency_ms": (time.perf_counter() - start) * 1000,
            "model_tag": self.model_tag,
        }

    def predict_winrate(self, state: StrongholdState | dict[str, Any]) -> dict[str, Any]:
        return self._estimates([LivePosition(StrongholdState.model_validate(state), self.catalog)])[
            0
        ]

    @torch.inference_mode()
    def select_action(
        self,
        state: StrongholdState | dict[str, Any],
        action_mask: dict[str, bool],
    ) -> dict[str, Any]:
        start = time.perf_counter()
        pos = LivePosition(StrongholdState.model_validate(state), self.catalog)
        moves = pos.legal_moves(action_mask)
        winrate = self._estimates([pos])[0]
        if self.policy is None:
            ranked = _heuristic_actions(
                pos, moves, not action_mask or action_mask.get("noop", False), self.top_k
            )
            coop = comp = winrate["perfect_prob"]
        else:
            ranked, coop, comp = _policy_actions(
                self.policy,
                encode_tactical(pos, moves, self.device),
                pos,
                moves,
                self.top_k,
            )
        self._log_decision("select_action", pos.state, ranked[0][0])
        return {
            "action": asdict(ranked[0][0]),
            "top_actions": [[asdict(action), prob] for action, prob in ranked],
            "value_coop": coop,
            "value_comp": comp,
            "winrate": winrate,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON numbers must be finite")
    return value


def create_bridge_server(
    engine: LiveBridgeEngine,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: object, allow: str | None = None) -> None:
            data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if allow:
                self.send_header("Allow", allow)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def send_error(
            self,
            code: int,
            message: str | None = None,
            explain: str | None = None,
        ) -> None:
            # BaseHTTPRequestHandler routes unimplemented verbs to send_error(501).
            if code == HTTPStatus.NOT_IMPLEMENTED:
                self._dispatch()
            else:
                self._json(code, {"error": message or HTTPStatus(code).phrase})

        def _dispatch(self) -> None:
            path = self.path.partition("?")[0]
            method = _ROUTES.get(path)
            if method is None:
                self._json(404, {"error": "Unknown path"})
                return
            if self.command != method:
                self._json(405, {"error": "Method not allowed"}, method)
                return
            try:
                self._respond(path, method)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                _LOG.exception("Request failed for %s", path)
                self._json(500, {"error": "Internal server error"})

        def _respond(self, path: str, method: str) -> None:
            if method == "GET":
                self._json(200, engine.health())
                return
            try:
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal():
                    raise ValueError("Expected a single nonnegative Content-Length")
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("Transfer-Encoding is unsupported")
                length = int(lengths[0])
                if length > _MAX_BODY:
                    self._json(413, {"error": "Request exceeds 2 MiB"})
                    return
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("Incomplete request body")
                obj = json.loads(
                    body.decode("utf-8"), parse_constant=_finite_float, parse_float=_finite_float
                )
                if path == "/v1/select_action":
                    request: SelectRequest | RepositionRequest | StrongholdState
                    request = SelectRequest.model_validate(obj)
                elif path == "/v1/suggest_reposition":
                    wrapped = obj if isinstance(obj, dict) and "state" in obj else {"state": obj}
                    request = RepositionRequest.model_validate(wrapped)
                else:
                    request = StrongholdState.model_validate(obj)
            except ValidationError as exc:
                issue = exc.errors(include_input=False, include_url=False)[0]
                field = ".".join(map(str, issue["loc"])) or "body"
                self._json(400, {"error": f"{field}: {issue['msg']}"})
                return
            except (ValueError, RecursionError) as exc:
                self._json(400, {"error": str(exc)})
                return
            if isinstance(request, SelectRequest):
                result = engine.select_action(request.state, request.action_mask)
            elif isinstance(request, RepositionRequest):
                result = engine.suggest_reposition(
                    request.state, request.max_candidates, request.top_k
                )
            else:
                result = engine.predict_winrate(request)
            self._json(200, result)

        do_GET = _dispatch  # noqa: N815 (stdlib HTTP method dispatch)
        do_POST = _dispatch  # noqa: N815

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ash-serve-live", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--surrogate-checkpoint", type=Path)
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--data-root", type=Path, help="V3_1 data directory or its protocol root")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    engine = LiveBridgeEngine(
        surrogate_checkpoint=args.surrogate_checkpoint,
        policy_checkpoint=args.policy_checkpoint,
        device=args.device,
        top_k=args.top_k,
        data_root=args.data_root,
    )
    with create_bridge_server(engine, args.host, args.port) as server:
        print(
            f"Stronghold live bridge listening on http://{args.host}:{server.server_port}",
            flush=True,
        )
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
