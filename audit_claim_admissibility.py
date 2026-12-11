"""Audit semantic preconditions of reconstructed claims."""

import json
from pathlib import Path
from collections import Counter

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2"
)

SOURCE = (
    ROOT / "attribution/cd72b92eb61f905b"
    / "attribution-results.json"
)

OUTPUT = ROOT / "claim-admissibility-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

records = json.loads(SOURCE.read_text())

results = []

for record in records:

    claim = record["original_claim"]
    proposition = claim.get("proposition")

    flags = []
    exclusion_reasons = []

    if not isinstance(proposition, str):
        exclusion_reasons.append("invalid_proposition_type")

    elif not proposition.strip():
        exclusion_reasons.append("empty_proposition")

    else:
        words = proposition.split()

        if len(words) < 3:
            flags.append("very_short_proposition")

        if not any(c.isalnum() for c in proposition):
            exclusion_reasons.append(
                "no_alphanumeric_content"
            )

    if not claim.get("supporting_excerpt", "").strip():
        flags.append("missing_supporting_excerpt")

    if claim.get("stance") == "indeterminate":
        flags.append("indeterminate_stance")

    if claim.get("epistemic_status") == "indeterminate":
        flags.append("indeterminate_epistemic_status")

    if record["stage"] == "P0":
        flags.append("title_only_reconstruction")

    results.append({
        "claim_id": record["claim_id"],
        "document_id": record["document_id"],
        "stage": record["stage"],
        "arm": record["arm"],
        "original_claim": claim,
        "admissible": not exclusion_reasons,
        "exclusion_reasons": exclusion_reasons,
        "flags": flags,
    })

invalid = [
    r for r in results
    if not r["admissible"]
]

summary = {
    "total_claims": len(results),
    "admissible_claims": len(results) - len(invalid),
    "inadmissible_claims": len(invalid),
    "exclusion_reasons": dict(Counter(
        reason
        for r in invalid
        for reason in r["exclusion_reasons"]
    )),
    "flags": dict(Counter(
        flag
        for r in results
        for flag in r["flags"]
    )),
    "inadmissible_by_stage": dict(Counter(
        r["stage"] for r in invalid
    )),
    "inadmissible_by_arm": dict(Counter(
        r["arm"] for r in invalid
    )),
}

for filename, data in (
    ("claim-audit.json", results),
    ("inadmissible-claims.json", invalid),
    ("summary.json", summary),
):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print(json.dumps(summary, indent=2))

print("\nINADMISSIBLE CLAIMS")

for record in invalid:
    print(json.dumps(record, indent=2))

print("\nOutput:", OUTPUT)
