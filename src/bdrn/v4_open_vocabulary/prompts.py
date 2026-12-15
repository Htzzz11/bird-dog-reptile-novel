"""Prompt rendering and external-text vocabulary validation."""

from __future__ import annotations

import json
import re
from pathlib import Path


VOCAB_KEYS = ("novel_superclass", "novel_subclass")
SUPER_NAMES = ("bird", "dog", "reptile")


def aliases(label: str, limit: int) -> tuple[str, ...]:
    values = []
    for value in label.split(","):
        value = value.strip().replace("_", " ")
        if value and value.casefold() not in {item.casefold() for item in values}:
            values.append(value)
    return tuple(values[:limit])


def prompt_groups(labels, templates: tuple[str, ...], alias_limit: int) -> list[tuple[str, ...]]:
    groups = []
    for label in labels:
        rendered = tuple(template.format(name) for name in aliases(str(label), alias_limit)
                         for template in templates)
        if not rendered:
            raise ValueError(f"label has no usable prompt text: {label!r}")
        groups.append(rendered)
    return groups


def load_vocabulary(path: Path | str) -> dict:
    with open(path) as stream:
        vocabulary = json.load(stream)
    if set(vocabulary) != set(VOCAB_KEYS):
        raise ValueError(f"vocabulary keys must be {VOCAB_KEYS}")
    if not isinstance(vocabulary["novel_superclass"], list):
        raise ValueError("novel_superclass must be a list")
    subclass = vocabulary["novel_subclass"]
    if not isinstance(subclass, dict) or set(subclass) != set(SUPER_NAMES):
        raise ValueError(f"novel_subclass keys must be {SUPER_NAMES}")
    for name, values in [("novel_superclass", vocabulary["novel_superclass"]), *subclass.items()]:
        if not values or not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError(f"{name} must contain nonempty strings")
        folded = [value.casefold().strip() for value in values]
        if len(folded) != len(set(folded)):
            raise ValueError(f"{name} contains duplicate entries")
    return vocabulary


def normalized_aliases(labels) -> set[str]:
    normalize = lambda text: re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    return {normalize(name) for label in labels for name in aliases(str(label), 100)}


def validate_external_vocabulary(vocabulary: dict, official_sub_names) -> None:
    official = normalized_aliases(official_sub_names)
    candidates = vocabulary["novel_superclass"] + [
        name for values in vocabulary["novel_subclass"].values() for name in values
    ]
    overlap = sorted(official & normalized_aliases(candidates))
    if overlap:
        raise ValueError(f"external vocabulary overlaps official subclass aliases: {overlap}")
