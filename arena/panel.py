"""Common visible-observation heuristics for four-seat Open 32."""

import numpy as np

START = 2_061_216_000
GAMES = 32
SEATS = 4


def decide(obs, formation):
    """Two policies with the same shop and equipment rules, different placement.
    Your policy receives only the current public observation. Indices are zero-based.
    """
    legal = np.flatnonzero(obs["primary_mask"]).tolist()
    g = obs["global_vec"]
    cards = obs["shop_tokens"]
    units = obs["unit_tokens"]
    tiles = obs["tile_tokens"]
    choices = obs["choice_tokens"]
    # Required strategy, event and reward choices. 127 can also be a sixth shop slot.
    picks = [i for i in legal if i >= 64 and (g[30] or not g[6])]
    if picks:

        def value(i):
            row = choices[i - 64]
            return row[7] - row[9] + row[14] + row[15] + row[11] / 4 - row[10]

        return max(picks, key=value), 0, 0

    # Use an empty legal tile. Both policies face right, one fills the first
    # available tile, the other places melee slightly ahead of ranged units.
    for p in legal:
        if 37 <= p < 47:
            allowed = np.flatnonzero(obs["place_tile_mask"][p - 37]).tolist()
            empty = [tile for tile in allowed if not tiles[tile, 21]]
            if empty:
                if formation == "scan":
                    return p, empty[0], 0
                x = 2 if units[p - 37, 16] else 4
                tile = min(empty, key=lambda t: abs(t % 9 - x) + abs(t // 9 - 1.5))
                return p, tile, 0

    for p in legal:
        if 32 <= p < 37:
            targets = np.flatnonzero(obs["equip_target_mask"][p - 32]).tolist()
            board = [i for i in targets if i >= 10]
            if board:
                return p, max(board, key=lambda i: units[i, 21] + units[i, 6]), 0

    # Complete promotions, fill the formation, then upgrade and look for pairs.
    offers = [i for i in legal if i < 5 and cards[i, 1]]
    upgrades = [i for i in offers if cards[i, 19]]
    if upgrades:
        return upgrades[0], 0, 0
    if 6 in legal and g[19] >= 0.5:
        return 6, 0, 0
    if offers and (g[19] < g[20] or any(cards[i, 18] > 0 for i in offers)):
        best = max(offers, key=lambda i: 3 * cards[i, 18] + cards[i, 20] + cards[i, 13])
        return best, 0, 0
    if 6 in legal:
        return 6, 0, 0
    for i in legal:
        if i < 5 and cards[i, 2] and g[22] < 0.6:
            return i, 0, 0
    if 5 in legal and g[10] >= 0.08 and g[28] < 0.6:
        return 5, 0, 0
    return (63 if 63 in legal else legal[0]), 0, 0
