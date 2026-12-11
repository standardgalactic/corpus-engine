"""Deterministic admissibility checks for epistemic operations."""

STANCE_LABELS = {
    "endorses",
    "examines",
    "refutes",
    "mixed",
    "indeterminate",
}

EPISTEMIC_LABELS = {
    "definition",
    "formal_result",
    "empirical_result",
    "computational_result",
    "hypothesis",
    "conjecture",
    "conceptual_argument",
    "methodological_proposal",
    "illustration",
    "reported_external_claim",
    "indeterminate",
}


def validate_claim(claim):

    reasons = []

    if not isinstance(claim, dict):
        return {
            "admissible": False,
            "reasons": ["invalid_claim_type"],
        }

    proposition = claim.get("proposition")

    if not isinstance(proposition, str):
        reasons.append("invalid_proposition_type")

    elif not proposition.strip():
        reasons.append("empty_proposition")

    elif not any(c.isalnum() for c in proposition):
        reasons.append("no_alphanumeric_content")

    stance = claim.get("stance")

    if (
        not isinstance(stance, str)
        or stance not in STANCE_LABELS
    ):
        reasons.append("invalid_stance")

    status = claim.get("epistemic_status")

    if (
        not isinstance(status, str)
        or status not in EPISTEMIC_LABELS
    ):
        reasons.append("invalid_epistemic_status")

    return {
        "admissible": not reasons,
        "reasons": reasons,
    }
