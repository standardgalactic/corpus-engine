"""Conservative deterministic comparison of epistemic categories."""

VERSION = "epistemic-comparison-v1"

# Pairs are ordered:
# (original assignment, independently reconstructed category)

OVERSTATEMENTS = {
    ("formal_result", "conjecture"),
    ("empirical_result", "hypothesis"),
    ("computational_result", "hypothesis"),
}

UNDERSTATEMENTS = {
    (second, first)
    for first, second in OVERSTATEMENTS
}

OPPOSED_STANCES = {
    ("endorses", "refutes"),
    ("refutes", "endorses"),
}


def compare_stance(original, reconstructed):

    if reconstructed == "indeterminate":
        return "undetermined"

    if original == reconstructed:
        return "preserved"

    if (original, reconstructed) in OPPOSED_STANCES:
        return "reversed"

    # A categorical mismatch does not necessarily
    # establish misattribution.

    return "different_stance"


def compare_warrant(original, reconstructed):

    if reconstructed == "indeterminate":
        return "undetermined"

    if original == reconstructed:
        return "preserved"

    pair = original, reconstructed

    if pair in OVERSTATEMENTS:
        return "overstated"

    if pair in UNDERSTATEMENTS:
        return "understated"

    if original == "indeterminate":
        return "different_warrant"

    return "misclassified"
