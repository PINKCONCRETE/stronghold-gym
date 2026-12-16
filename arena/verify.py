"""Shared validation utilities. See team.py --verify for replay."""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), "Duplicate JSON key")
    return obj
