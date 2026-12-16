"""Your local entry point for: python arena/panel.py --policy custom --out my.jsonl."""


def act(obs):
    """Return (primary, slot, direction) for one visible observation.

    Replace this example with your policy. Edit only your local copy.
    Use obs["primary_mask"], obs["place_tile_mask"] and obs["equip_target_mask"].
    For a recurrent policy, optionally add a reset() function for each new game.
    """
    from panel import decide

    return decide(obs, "center")
