"""Information-order comparison of epistemic properties."""

from collections import Counter

VERSION = "epistemic-information-order-v1"

VALUES = frozenset({
    "present",
    "absent",
    "unspecified",
})


def information_leq(left, right):
    """Return whether left carries no more commitment than right."""

    if left not in VALUES or right not in VALUES:
        raise ValueError((left, right))

    return left == right or left == "unspecified"


def compare_property(reference, observed):
    """Classify a reference-relative epistemic transition."""

    if reference not in VALUES:
        raise ValueError(reference)

    if observed not in VALUES:
        return "invalid"

    if reference == observed:
        return "agreement"

    if observed == "unspecified":
        return "reduced_commitment"

    if reference == "unspecified":
        return "increased_commitment"

    return "polarity_reversal"


def compare_vectors(reference, observed):
    """Compare complete elementary property vectors."""

    if set(reference) != set(observed):
        raise ValueError("Property sets differ")

    transitions = {
        name: compare_property(
            reference[name],
            observed[name],
        )
        for name in reference
    }

    counts = Counter(transitions.values())

    valid = counts["invalid"] == 0

    conservative = (
        valid
        and all(
            information_leq(
                observed[name],
                reference[name],
            )
            for name in reference
        )
    )

    return {
        "version": VERSION,
        "valid": valid,
        "exact": (
            valid
            and counts["agreement"] == len(reference)
        ),
        "conservative": conservative,
        "transitions": transitions,
        "counts": dict(counts),
    }


def aggregate_comparisons(comparisons):
    """Aggregate without collapsing transition types."""

    counts = Counter()

    for comparison in comparisons:
        counts.update(comparison["counts"])

    n = sum(counts.values())

    labels = (
        "agreement",
        "reduced_commitment",
        "increased_commitment",
        "polarity_reversal",
        "invalid",
    )

    return {
        "version": VERSION,
        "vectors": len(comparisons),
        "elementary_assignments": n,
        "exact_vectors": sum(
            c["exact"] for c in comparisons
        ),
        "conservative_vectors": sum(
            c["conservative"] for c in comparisons
        ),
        "valid_vectors": sum(
            c["valid"] for c in comparisons
        ),
        "counts": {
            label: counts[label]
            for label in labels
        },
        "fractions": {
            label: counts[label] / n if n else None
            for label in labels
        },
    }
