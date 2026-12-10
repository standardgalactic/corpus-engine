"""Stable identifiers for unordered manuscript relationships."""

import hashlib


def relationship_key(a, b):
    """Return a symmetric identifier for a pair of families."""

    return hashlib.sha256(
        "\n".join(sorted([a, b])).encode("utf-8")
    ).hexdigest()
