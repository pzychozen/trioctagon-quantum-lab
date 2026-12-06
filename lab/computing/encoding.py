"""Explicit classical input scale/offset; quantum gates and bounds stay accepted."""

import copy

from ..program import number


def encode_row(row, settings):
    rules = settings.get("input_transform", {})
    if not isinstance(rules, dict) or set(rules) - set(row["inputs"]):
        raise ValueError("Input transform names must match declared inputs.")
    result = copy.deepcopy(row)
    for name, rule in rules.items():
        if not isinstance(rule, dict) or set(rule) - {"scale", "offset"}:
            raise ValueError(
                "Input encoding supports explicit finite scale and offset only."
            )
        result["inputs"][name] = number(
            number(rule.get("scale", 1.0)) * number(row["inputs"][name])
            + number(rule.get("offset", 0.0))
        )
    return result
