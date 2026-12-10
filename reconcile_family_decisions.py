#!/usr/bin/env python3

import hashlib
import json

from corpus_configuration import inventory_directory


ROOT = inventory_directory()

LEDGER = ROOT.parent / "family-decision-ledger.json"


def read(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


from relationship_identity import relationship_key


ledger = read(LEDGER)["decisions"]

candidates = read(
    ROOT / "candidate-family-relationships.json"
)

families = read(
    ROOT / "manuscript-families.json"
)

family_ids = {
    family["provisional_family_id"]
    for family in families
}

current = {}

for pair in candidates:

    key = relationship_key(
        pair["family_a"],
        pair["family_b"],
    )

    if key in current:
        raise ValueError(
            f"Duplicate candidate relationship: {key}"
        )

    current[key] = pair


historical_keys = set(ledger)
current_keys = set(current)

retained = historical_keys & current_keys
new = current_keys - historical_keys
absent = historical_keys - current_keys

active = []
inactive = []

for key in sorted(historical_keys):

    decision = ledger[key]

    if (
        decision["family_a"] in family_ids
        and decision["family_b"] in family_ids
    ):
        active.append(decision)
    else:
        inactive.append(decision)


comparisons = []

for key in sorted(retained):

    before = ledger[key]["historical_evidence"]
    after = current[key]

    comparisons.append({
        "relationship_id": key,
        "title_a": after["title_a"],
        "title_b": after["title_b"],
        "similarities": {
            field: {
                "previous": before.get(field),
                "current": after.get(field),
                "difference": round(
                    after[field] - before[field],
                    8,
                ),
            }
            for field in [
                "title_similarity",
                "abstract_similarity",
                "body_similarity",
                "review_score",
            ]
        },
    })


summary = {
    "historical_decisions": len(ledger),
    "current_candidates": len(current),
    "retained_candidate_identities": len(retained),
    "new_candidate_identities": len(new),
    "historical_candidates_not_redetected": len(absent),
    "historical_decisions_with_existing_families":
        len(active),
    "historical_decisions_with_missing_families":
        len(inactive),
    "candidate_identity_sets_equal":
        historical_keys == current_keys,
    "new_relationship_review_required": bool(new),
}


report = {
    "summary": summary,
    "retained_relationships": comparisons,
    "new_candidates": [
        current[key]
        for key in sorted(new)
    ],
    "historical_candidates_not_redetected": [
        ledger[key]
        for key in sorted(absent)
    ],
    "active_historical_decisions": active,
    "inactive_historical_decisions": inactive,
}


output = ROOT / "family-decision-reconciliation.json"

temporary = output.with_suffix(".json.tmp")

temporary.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

temporary.replace(output)

print(json.dumps(summary, indent=2))

for comparison in comparisons:

    print()
    print(comparison["title_a"])
    print(comparison["title_b"])

    for field, values in comparison["similarities"].items():

        print(
            f"  {field}: "
            f'{values["previous"]:.6f} -> '
            f'{values["current"]:.6f} '
            f'({values["difference"]:+.8f})'
        )
