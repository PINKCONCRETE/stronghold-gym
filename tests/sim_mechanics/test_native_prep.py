"""Python player boundary and independent comparisons to the pinned JS rules."""

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

native = pytest.importorskip("ash_battle_batch")
ROOT = Path(__file__).resolve().parents[2]
BANDS = ("band_bonus", "band_sarkazb", "band_amedic", "band_amiya")
GIFTS = ("band_bonus", "band_pith", "band_mech", "band_amiya")
SEED = 97330
BUY = {"t": "g.buy", "slot": 0}
MOVE = {"t": "g.move", "uid": 1, "to": {"area": "board", "row": 9, "col": 3}, "dir": "RIGHT"}
READY = {"t": "g.ready", "ready": True}
requires_node = pytest.mark.skipif(
    os.getenv("ASH_PREP_ORACLE") != "1", reason="Set ASH_PREP_ORACLE=1 to run the separate referee"
)


def oracle(**payload: Any) -> dict[str, Any]:
    cmd = [
        "node",
        "--import",
        "./scripts/v7/catalog_source.mjs",
        "tests/sim_mechanics/native_prep_oracle.mjs",
    ]
    raw = subprocess.check_output(cmd, input=json.dumps(payload).encode(), cwd=ROOT, timeout=90)
    result: dict[str, Any] = json.loads(raw)
    assert result["rev"] == native.NativeMatchOpening.ruleset()[1]
    return result


def start(bands: tuple[str, ...] = BANDS, seed: int = SEED) -> Any:
    match = native.NativeMatchOpening("mode_multi_abyss", seed, 4)
    while (seat := json.loads(match.observation())["active"]) is not None:
        match.pick(seat, bands[seat])
    match.start_round_one()
    match.first_prep_wire()
    return match


def apply(match: Any, seat: int, action: dict[str, Any]) -> None:
    match.prep_command(seat, json.dumps(action).encode())


def test_preparation_visibility_and_atomic_rejections() -> None:
    m = start()
    track, revision, version = m.ruleset()
    assert track in ("season01", "preview")
    assert revision == (ROOT / f"crates/ash-sim/rules/{track}.rev").read_text().strip()
    assert version == "act3autochess@V3_1_1"
    with pytest.raises(ValueError, match="inactive"):
        m.prep_view(1)
    v = json.loads(m.prep_view(0))
    assert len(v["tiles"]) == len(v["board"]) == 36
    assert v["seat"] == 0 and v["band"] == BANDS[0]
    assert v["shop"]["slots"][0]["price"] == 2
    apply(m, 0, BUY)
    trace = m.prep_view(0)
    for key in ("schedule", "stock", "seed", "rng", "seats", "poolCopies", "meta", "boughtRound"):
        assert f'"{key}"'.encode() not in trace
    before = m.save_state()
    rejected: list[tuple[int, dict[str, Any]]] = [
        (1, BUY),
        (0, {"t": "g.ready"}),
        (0, {"t": "g.buy", "slot": 91}),
        (0, dict(MOVE, dir="OTHER")),
        (0, dict(MOVE, uid=5555)),
        (0, dict(MOVE, to={"area": "board", "row": 8, "col": 3})),
        (0, {"t": "g.unknown"}),
    ]
    for seat, invalid in rejected:
        with pytest.raises(ValueError):
            apply(m, seat, invalid)
        assert m.save_state() == before
    copy = native.NativeMatchOpening.from_snapshot(before)
    for game in (m, copy):
        apply(game, 0, MOVE)
        view = json.loads(game.prep_view(0))
        p = view["board"][1]
        assert (p["uid"], p["row"], p["col"], p["dir"]) == (1, 9, 3, "RIGHT")
        apply(game, 0, READY)
        assert game.prep_seat() == 1
        assert all(x is None for x in json.loads(game.prep_view(1))["hand"])
    assert copy.save_state() == m.save_state()


def second_prep(game: Any, actions: list[tuple[int, dict[str, Any]]]) -> None:
    for seat, command in actions:
        apply(game, seat, command)
    game.resolve_normal_fields()
    game.resolve_post_combat()
    game.settle_round_one()
    game.advance_prep_wire()


def promotion_preparation() -> Any:
    game = start(seed=97337)
    if game.ruleset()[0] != "season01":
        pytest.skip("The pinned promotion case starts in the second round")
    apply(game, 0, BUY)
    apply(game, 0, dict(BUY, slot=2))
    for seat in range(4):
        apply(game, seat, READY)
    game.resolve_normal_fields()
    game.resolve_post_combat()
    game.settle_round_one()
    game.advance_prep_wire()
    return game


def test_reprise_promotions_restore_and_reject_without_cost() -> None:
    match = promotion_preparation()
    claim = {"t": "g.reward", "idx": 0}
    before = match.save_state()
    with pytest.raises(ValueError):
        apply(match, 0, claim)
    assert match.save_state() == before
    apply(match, 0, dict(BUY, slot=1))
    view = json.loads(match.prep_view(0))
    assert view["stats"]["merges"] == 1
    assert view["shop"]["rewardOffer"]["queued"] == 1
    assert view["shop"]["rewardOffer"]["source"] == "merge"
    assert "offers" not in view
    assert "stock" not in view
    for queued in (1, 0):
        before = match.save_state()
        with pytest.raises(ValueError):
            apply(match, 0, dict(claim, idx=3))
        assert match.save_state() == before
        replica = native.NativeMatchOpening.from_snapshot(before)
        assert replica.first_prep_wire() == match.first_prep_wire()
        for game in (match, replica):
            assert json.loads(game.prep_view(0))["shop"]["rewardOffer"]["queued"] == queued
            apply(game, 0, claim)
        assert replica.save_state() == match.save_state()
    assert not json.loads(match.prep_view(0))["shop"].get("rewardOffer")
    assert json.loads(match.prep_view(0))["funds"] == 3
    assert json.loads(match.purchase_state())["stats"]["buys"] == 3


@requires_node
def test_reprise_reward_queue_matches_referee_all_picks() -> None:
    # Use all nine combinations at the same promotion plus two board merges.
    game = promotion_preparation()
    checkpoint = game.save_state()
    earlier = [(0, BUY), (0, dict(BUY, slot=2)), *((i, READY) for i in range(4))]
    left = dict(MOVE, uid=1, to={"area": "board", "row": 10, "col": 3}, dir="LEFT")
    right = dict(MOVE, uid=2, to={"area": "board", "row": 12, "col": 3}, dir="RIGHT")
    cases: list[dict[str, Any]] = []
    for prefix, i, j in [
        *[((), a, b) for a in range(3) for b in range(3)],
        ((left,), 0, 0),
        ((left, right), 2, 1),
    ]:
        commands = [
            *prefix,
            dict(BUY, slot=1),
            {"t": "g.reward", "idx": i},
            {"t": "g.reward", "idx": j},
            {"t": "g.sell", "uid": 4},  # All three base copies return to shared stock.
        ]
        cases.append(
            dict(
                seed=97337,
                bands=BANDS,
                actions=earlier,
                nextPrep=True,
                roundTwo=[(0, a) for a in commands],
            )
        )
    refs = oracle(cases=cases)["cases"]
    for case, expected in zip(cases, refs, strict=True):
        m = native.NativeMatchOpening.from_snapshot(checkpoint)
        for (_, action), ref in zip(case["roundTwo"], expected["roundTwo"], strict=True):
            apply(m, 0, action)
            check_view(m, ref)
            view = json.loads(m.prep_view(0))
            assert view["shop"].get("rewardOffer") == ref.get("reward")
            assert view["shop"]["freeRefreshes"] == ref["freeRefreshes"]
            assert view["stats"]["merges"] == ref["merges"]
            state = json.loads(m.purchase_state())
            assert state["stock"] == ref["stock"]
            assert state["rng"]["shop"] == ref["rngShop"]
            assert state["round"].get("command:promote", 0) == ref["promotions"]
            assert state["stats"]["buys"] == ref["purchases"]
            assert m.first_prep_wire() == base64.b64decode(ref["wire"])


@requires_node
@pytest.mark.parametrize(("seed", "col"), [(97371, 3), (97373, 4)])
def test_skillful_does_not_block_the_first_refresh_without_an_award(seed: int, col: int) -> None:
    # Both openings have Caster #09 and Sniper #17 to activate Skillful.
    game = start(seed=seed)
    actions: list[tuple[int, dict[str, Any]]] = [(0, BUY), (0, dict(BUY, slot=2))]
    for uid in (1, 2):
        to = {"area": "board", "row": 9 + uid, "col": col}
        actions.append((0, dict(MOVE, uid=uid, to=to)))
    actions.extend((seat, READY) for seat in range(4))
    refresh = [(0, {"t": "g.refresh"})] * 2
    payload = dict(seed=seed, bands=BANDS, actions=actions, nextPrep=True, roundTwo=refresh)
    refs = oracle(cases=[payload, dict(payload, viewsOnly=True)])["cases"]
    second_prep(game, actions)
    snapshot = json.loads(game.ready_snapshot())["seats"][0]
    assert snapshot["bonds"]["skillfulShip"]["active"]
    assert snapshot["round"]["refreshes"] == 0
    for i, ((seat, action), full, visible) in enumerate(
        zip(refresh, refs[0]["roundTwo"], refs[1]["roundTwo"], strict=True), 1
    ):
        assert {k: v for k, v in full.items() if k != "wire"} == visible
        apply(game, seat, action)
        check_view(game, visible)
        state = json.loads(game.purchase_state())
        assert state["round"]["refreshes"] == i
        assert state["stock"] == visible["stock"]
        assert state["rng"]["shop"] == visible["rngShop"]
        assert game.first_prep_wire() == base64.b64decode(full["wire"])


@requires_node
@pytest.mark.parametrize("round_no", [1, 2])
def test_first_refresh_refunds_the_active_command_each_round(round_no: int) -> None:
    bands = ("band_siracusa", *BANDS[1:])
    game = start(bands)
    refresh = [(0, {"t": "g.refresh"})] * 2
    ready = [(seat, READY) for seat in range(4)]
    earlier = ready if round_no == 2 else []
    payload = dict(
        seed=SEED,
        bands=bands,
        actions=ready if earlier else refresh,
        nextPrep=bool(earlier),
        roundTwo=refresh if earlier else [],
        viewsOnly=True,
    )
    ref = oracle(cases=[payload])["cases"][0]
    if earlier:
        second_prep(game, earlier)
    before = json.loads(game.save_state())["prepLive"]["seats"][0]
    rows = ref["roundTwo" if earlier else "after"]
    for i, ((seat, cmd), row) in enumerate(zip(refresh, rows, strict=True), 1):
        apply(game, seat, cmd)
        check_view(game, row)
        state = json.loads(game.purchase_state())
        assert state["rng"]["shop"] == row["rngShop"]
        assert state["funds"] == before["funds"] - i + 1
        assert state["round"]["spent"] == i
        current = json.loads(game.save_state())["prepLive"]["seats"][0]
        assert current["fundsGained"] == before["fundsGained"] + 1 == row["incomeTotal"]


@requires_node
@pytest.mark.parametrize("first", [0, 1])
def test_reprise_can_draw_and_stack_the_actual_reward_cards(first: int) -> None:
    # The first offer includes Greyy, the second includes Harold. One
    # consumes the meta RNG for equipment, the other adds layers to both of his bonds.
    earlier = [(0, dict(BUY, slot=i)) for i in (1, 2)]
    earlier.extend((s, READY) for s in range(4))
    actions = [(0, BUY), (0, {"t": "g.reward", "idx": first}), (0, {"t": "g.reward", "idx": 2})]
    payload = dict(seed=97340, bands=BANDS, actions=earlier, nextPrep=True, roundTwo=actions)
    ref = oracle(cases=[payload])["cases"][0]
    game = start(seed=97340)
    second_prep(game, earlier)
    for (s, cmd), expected in zip(actions, ref["roundTwo"], strict=True):
        apply(game, s, cmd)
        check_view(game, expected)
        state = json.loads(game.purchase_state())
        assert state["rng"]["meta"] == expected["rngMeta"]
        assert state["rng"]["shop"] == expected["rngShop"]
        assert state["stock"] == expected["stock"]
        assert game.first_prep_wire() == base64.b64decode(expected["wire"])
    final = json.loads(game.purchase_state())
    assert sum(p is not None for p in final["temp"]) == first
    for key in ("victoriaShip", "kjeragShip"):
        assert final["layers"][key] == expected["layers"][key] == 4


@requires_node
def test_manual_refresh_counts_follow_a_reward_piece_between_hand_and_board() -> None:
    # The two rewards arrive after three rolls. The new owner's first roll
    # counts even on the bench. A move does not reset this record.
    seed = 97393
    game = start(seed=seed)
    earlier = [(0, dict(BUY, slot=i)) for i in (1, 2)]
    earlier.extend((s, READY) for s in range(4))
    actions: list[tuple[int, dict[str, Any]]] = [(0, {"t": "g.refresh"})] * 3
    actions.extend(
        [
            (0, dict(BUY, slot=1)),
            (0, {"t": "g.reward", "idx": 0}),
            (0, {"t": "g.reward", "idx": 1}),
            (0, {"t": "g.sell", "uid": 4}),
            (0, {"t": "g.sell", "uid": 6}),
            (0, {"t": "g.refresh"}),
            (0, dict(MOVE, uid=5, to={"area": "board", "row": 10, "col": 3})),
            (0, {"t": "g.refresh"}),
        ]
    )
    ref = oracle(
        cases=[dict(seed=seed, bands=BANDS, actions=earlier, nextPrep=True, roundTwo=actions)]
    )["cases"][0]
    second_prep(game, earlier)
    for j, ((seat, cmd), view) in enumerate(zip(actions, ref["roundTwo"], strict=True)):
        apply(game, seat, cmd)
        check_view(game, view)
        assert game.first_prep_wire() == base64.b64decode(view["wire"])
        live = json.loads(game.save_state())["prepLive"]["seats"][seat]
        assert live["layers"] == view["layers"]
        seen = {
            str(p["uid"]): p["meta"]["round"]
            for p in live["board"] + live["hand"]
            if p and p.get("meta", {}).get("round")
        }
        assert seen == view["pieceRounds"]
        if j == 8:
            game = native.NativeMatchOpening.from_snapshot(game.save_state())
    key = "garrison:SERVER_GAIN_BOND_LAYER_BY_REFRESH_CNT:refreshes"
    assert seen["5"] == {"r": 2, "n": {key: 2}}


@requires_node
@pytest.mark.parametrize("seed", [97393, 97522])
def test_level_based_layers_use_current_shop_when_accepting_a_reward(seed: int) -> None:
    game = start(seed=seed)
    earlier = [(0, dict(BUY, slot=i)) for i in (1, 2)]
    earlier.extend((s, READY) for s in range(4))
    actions: list[tuple[int, dict[str, Any]]] = [(0, {"t": "g.refresh"})] * 3
    actions.extend([(0, dict(BUY, slot=1)), (0, {"t": "g.reward", "idx": 2})])
    ref = oracle(
        cases=[dict(seed=seed, bands=BANDS, actions=earlier, nextPrep=True, roundTwo=actions)]
    )["cases"][0]
    second_prep(game, earlier)
    for (seat, cmd), view in zip(actions, ref["roundTwo"], strict=True):
        before = json.loads(game.purchase_state())
        apply(game, seat, cmd)
        check_view(game, view)
        assert game.first_prep_wire() == base64.b64decode(view["wire"])
        if cmd["t"] == "g.reward":
            state = json.loads(game.purchase_state())
            assert state["layers"]["yanShip"] == view["layers"]["yanShip"]
            delta = state["layers"]["yanShip"] - before["layers"].get("yanShip", 0)
            assert delta == before["shop"]["level"]


def test_starting_gifts_keep_pool_copies_and_uids_separate() -> None:
    m = start(GIFTS)
    raw = json.loads(m.ready_snapshot())["seats"]
    for seat, unit in ((1, "chess_char_3_22_a"), (2, "chess_char_5_22_a")):
        p = raw[seat]["hand"][9]
        assert (p["id"], p["uid"], p.get("poolCopies", 0)) == (unit, seat, 0)
        assert raw[seat]["round"]["gainedChess"] == 1
    apply(m, 0, BUY)
    assert json.loads(m.prep_view(0))["hand"][9]["uid"] == 3


def pieces(v: dict[str, Any]) -> dict[str, Any]:
    def brief(p: Any) -> Any:
        return p and [p["uid"], p["id"], p["kind"], [[i["uid"], i["id"]] for i in p["items"]]]

    return {
        "bench": list(map(brief, v["hand"])),
        "items": list(map(brief, v["temp"])),
        "board": sorted([*brief(p), p["row"], p["col"], p["dir"]] for p in v["board"] if p),
    }


def check_view(m: Any, ref: dict[str, Any]) -> None:
    seat = ref["seat"]
    v = json.loads(m.prep_view(seat))
    for key in ("seat", "stage", "lp", "funds"):
        assert v[key] == ref[key]
    assert v["shop"]["slots"] == ref["slots"]
    assert pieces(v) == ref["visible"]
    state = json.loads(m.ready_snapshot())["seats"][seat]
    assert state["round"]["gainedChess"] == ref["gained"]
    assert [p and [p["uid"], p["id"], p.get("poolCopies", 0)] for p in state["hand"]] == ref["hand"]


@requires_node
@pytest.mark.parametrize("bands", [BANDS, GIFTS])
def test_private_views_follow_upstream(bands: tuple[str, ...]) -> None:
    actions: list[dict[str, Any]] = [
        BUY,
        dict(MOVE, uid=3 if bands == GIFTS else 1),
        {"t": "g.freeze"},
    ]
    case = dict(seed=SEED, bands=bands, actions=[[0, a] for a in actions])
    ref = oracle(cases=[case])["cases"][0]
    m = start(bands)
    assert ref["before"] == json.loads(m.purchase_state())["stock"]
    check_view(m, ref["initial"][0])
    for action, expected in zip(actions, ref["after"], strict=True):
        apply(m, 0, action)
        check_view(m, expected)
    apply(m, 0, READY)
    for i in range(1, 4):
        check_view(m, ref["initial"][i])
        apply(m, i, READY)
    assert m.prep_seat() is None


@requires_node
def test_reprise_counter_is_only_display_metadata_in_battle() -> None:
    m = start()
    apply(m, 0, BUY)
    apply(m, 0, MOVE)
    for seat in range(4):
        apply(m, seat, READY)
    if m.ruleset()[0] == "preview":
        with pytest.raises(ValueError, match="preview"):
            m.resolve_normal_fields()
        return
    raw = json.loads(m.normal_fields())[0]
    pool = native.NativeFieldPool(1)
    fields = []
    for current in (0, 1):
        raw["players"][0]["bandProgress"]["progress"]["current"] = current
        fields.append(json.dumps(raw).encode())
    reference = oracle(fields=list(map(json.loads, fields)))["fields"]
    actual = list(map(json.loads, pool.resolve_raw(fields)))
    assert actual == reference and actual[0] == actual[1]
    assert actual[0]["ticks"] > 0
    for change in (
        {"progressType": "other"},
        {"progress": {"current": 2, "total": 1}},
        {"progress": {"current": 0, "total": 2}},
        {"applyBuff": True},
    ):
        invalid = json.loads(fields[0])
        invalid["players"][0]["bandProgress"].update(change)
        with pytest.raises(ValueError, match="bandProgress"):
            pool.resolve_raw([json.dumps(invalid).encode()])


@requires_node
@pytest.mark.parametrize("seed", [97330, 97331])
def test_prep_through_a_full_round_with_reprise(seed: int) -> None:
    # 97331 keeps the Ursus conversion card in hand. Its effective hook runs
    # during the next preparation, and only for deployed owners.
    m = start(seed=seed)
    if m.ruleset()[0] != "season01":
        pytest.skip("Preview is restricted to preparation")
    actions: list[tuple[int, dict[str, Any]]] = []
    for seat in range(4):
        v = json.loads(m.prep_view(seat))
        slot = next(i for i, x in enumerate(v["shop"]["slots"]) if x and x["kind"] == "chess")
        for action in (dict(BUY, slot=slot), READY):
            apply(m, seat, action)
            actions.append((seat, action))
    if seed == 97331:
        assert any(
            card and card["id"] == "chess_char_1_01_a"
            for seat in json.loads(m.ready_snapshot())["seats"]
            for card in seat["hand"]
        )
    m.resolve_normal_fields()
    m.resolve_post_combat()
    m.settle_round_one()
    m.advance_prep_wire()
    case = dict(seed=seed, bands=BANDS, actions=actions, nextPrep=True)
    result = oracle(cases=[case])["cases"][0]
    assert json.loads(m.purchase_state())["stock"] == result["stock"]
    for seat, expected in enumerate(result["next"]):
        assert json.loads(m.prep_view(seat))["round"] == 2
        check_view(m, expected)
        apply(m, seat, READY)


@requires_node
@pytest.mark.parametrize(
    ("seed", "band", "card"),
    [
        (97330, "sargon", "chess_char_1_02_a"),
        (97334, "mlynar", "chess_char_1_04_a"),
        (97346, "ursus", "chess_char_1_16_a"),
    ],
)
def test_purchase_band_effects(seed: int, band: str, card: str) -> None:
    if native.NativeMatchOpening.ruleset()[0] != "season01":
        pytest.skip("Pinned opening cards apply to season01")
    lineup = ("band_" + band, *BANDS[1:])
    m = start(lineup, seed)
    assert json.loads(m.prep_view(0))["shop"]["slots"][1]["id"] == card
    actions = [dict(BUY, slot=1)]
    case = dict(seed=seed, bands=lineup, actions=[[0, action] for action in actions])
    ref = oracle(cases=[case])["cases"][0]
    for action, expected in zip(actions, ref["after"], strict=True):
        apply(m, 0, action)
        check_view(m, expected)
        state = json.loads(m.save_state())["prepLive"]["seats"][0]
        cmd = state["command"]
        assert state.get("pendingFunds", 0) == expected["pending"]
        assert state["shop"]["upgradePrice"] == expected["upgradePrice"]
        assert cmd["records"][cmd["currentEffectId"]]["currentCost"] == expected["cost"]
        assert state["counters"].get("command:discount", 0) == expected["discount"]
        assert state["counters"].get("band:mlynar", 0) == expected["income"]
        assert state["counters"].get("band:mlynar:r", 0) == expected["incomeRound"]


@requires_node
@pytest.mark.parametrize("count", [1, 2])
def test_deput_layers_at_end_of_preparation(count: int) -> None:
    if native.NativeMatchOpening.ruleset()[0] != "season01":
        pytest.skip("Pinned opening cards apply to season01")
    seed = 97364
    m = start(seed=seed)
    actions: list[tuple[int, dict[str, Any]]] = []
    for index in range(1, count + 1):
        actions.append((0, dict(BUY, slot=index)))
        actions.append((0, dict(MOVE, uid=index, to=dict(area="board", row=9, col=2 + index))))
    actions.extend((seat, READY) for seat in range(4))
    for seat, action in actions:
        apply(m, seat, action)
    original = m.save_state()
    case = dict(seed=seed, bands=BANDS, actions=actions, checkPrepEnd=True)
    result = oracle(cases=[case])["cases"][0]
    expected = result["activeLayers"]
    # Two helpers activate the +2 grant. The second unit adds one more to the leading bond.
    assert expected[0].get("deputShip", 0) == (3 if count == 2 else 0)
    for seat, ref in zip(json.loads(m.end_prep_snapshot())["seats"], expected, strict=True):
        assert {k: b["layers"] for k, b in seat["bonds"].items() if b["active"]} == ref
    assert original == m.save_state()


@requires_node
def test_scheduled_grants_only_fire_on_their_round() -> None:
    if native.NativeMatchOpening.ruleset()[0] != "season01":
        pytest.skip("Preview is restricted to preparation")
    # Two R1 gifts, five later preparation rewards and a recurring R4 grant.
    bands = ["pith", "mech", "smith", "lmlee", "fang", "jesica", "damaztic", "harold"]
    lineups = [(BANDS[0], "band_" + band, *BANDS[2:]) for band in bands]
    cases = [
        dict(
            seed=SEED,
            bands=lineup,
            actions=[[i, READY] for i in range(4)],
            nextPrep=True,
            checkNextWire=True,
        )
        for lineup in lineups
    ]
    for lineup, result in zip(lineups, oracle(cases=cases)["cases"], strict=True):
        m = start(lineup)
        for seat, expected in enumerate(result["initial"]):
            check_view(m, expected)
            apply(m, seat, READY)
        m.resolve_normal_fields()
        m.resolve_post_combat()
        m.settle_round_one()
        wire = m.advance_prep_wire()
        assert wire == base64.b64decode(result["nextWire"]), lineup
        assert json.loads(m.purchase_state())["stock"] == result["stock"]
        for seat, expected in enumerate(result["next"]):
            check_view(m, expected)
            apply(m, seat, READY)


@requires_node
def test_opening_grid_tracks_both_drafts_and_all_private_shops() -> None:
    # One oracle process for the grid, separate match and RNG for every opening.
    actions: list[dict[str, Any]] = [BUY, {"t": "g.freeze"}]
    panel = [(seed, BANDS if seed % 2 else GIFTS) for seed in range(SEED, SEED + 64)]
    cases = [
        dict(seed=seed, bands=bands, actions=[[0, a] for a in actions]) for seed, bands in panel
    ]
    for (seed, bands), ref in zip(panel, oracle(cases=cases)["cases"], strict=True):
        m = start(bands, seed)
        check_view(m, ref["initial"][0])
        assert ref["before"] == json.loads(m.purchase_state())["stock"], seed
        for action, expected in zip(actions, ref["after"], strict=True):
            apply(m, 0, action)
            check_view(m, expected)
        apply(m, 0, READY)
        for seat in range(1, 4):
            check_view(m, ref["initial"][seat])
            apply(m, seat, READY)
        assert m.prep_seat() is None


@requires_node
def test_round_two_grid_never_hides_a_different_failure() -> None:
    if native.NativeMatchOpening.ruleset()[0] != "season01":
        pytest.skip("Preview is restricted to preparation")
    from examples.native_prep import make_policy

    # A blocked case must fail at the reviewed mechanic, or pass every check.
    # A missing result is never a successful simulation.
    open_issues = {
        97334: "enemy_1288_duskls",
        97335: "enemy_1288_duskls",
        97339: "enemy_1131_sbeast",
        97350: "enemy_1305_mhslim",
        97356: "enemy_1064_snsbr",
        97379: "enemy_1305_mhslim",
        97380: "terrain effect 5 on entity 2",
        97393: "enemy_10083_hlbird",
    }
    cases: list[dict[str, Any]] = []
    blocked: dict[int, str] = {}
    for seed in range(SEED, SEED + 64):
        m = start(seed=seed)
        actions: list[list[Any]] = []
        for seat in range(4):
            act = make_policy(seat)
            while m.prep_seat() == seat:
                assert len(actions) < 8, seed
                action = act(json.loads(m.prep_view(seat)))
                apply(m, seat, action)
                actions.append([seat, action])
        try:
            m.resolve_normal_fields()
        except ValueError as exc:
            msg = str(exc)
            assert seed in open_issues and msg.endswith(open_issues[seed]), (seed, msg)
            assert "unmapped enemy kit" in msg or seed == 97380, (seed, msg)
            blocked[seed] = msg
            continue
        cases.append(dict(seed=seed, bands=BANDS, actions=actions, nextPrep=True))
    assert len(cases) + len(blocked) == 64 and len(cases) >= 56
    refs = oracle(cases=cases)["cases"]
    for case, result in zip(cases, refs, strict=True):
        m = start(seed=case["seed"])
        for seat, action in case["actions"]:
            apply(m, seat, action)
        m.resolve_normal_fields()
        m.resolve_post_combat()
        m.settle_round_one()
        m.advance_prep_wire()
        assert result["stock"] == json.loads(m.purchase_state())["stock"]
        for seat, expected in enumerate(result["next"]):
            assert json.loads(m.prep_view(seat))["round"] == 2
            check_view(m, expected)
            apply(m, seat, READY)
    print(f"R2 checked {len(cases)}/64, blocked {sorted(blocked)}")
