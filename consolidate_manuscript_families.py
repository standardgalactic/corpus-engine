#!/usr/bin/env python3

import hashlib
import json

from collections import defaultdict
from pathlib import Path


from corpus_configuration import inventory_directory

ROOT = inventory_directory()


def read_json(name):
    return json.loads(
        (ROOT / name).read_text(encoding="utf-8")
    )


def write_json(name, data):
    (ROOT / name).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )


families = read_json("manuscript-families.json")

candidates = read_json(
    "candidate-family-relationships.json"
)

within = read_json(
    "within-family-similarities.json"
)


# Reconcile current candidates against persistent decisions.

ledger_path = ROOT.parent / "family-decision-ledger.json"

ledger = json.loads(
    ledger_path.read_text(encoding="utf-8")
)["decisions"]


from relationship_identity import relationship_key


current_candidates = {}

for pair in candidates:

    key = relationship_key(
        pair["family_a"],
        pair["family_b"],
    )

    if key in current_candidates:
        raise ValueError(
            f"Duplicate candidate relationship: {key}"
        )

    current_candidates[key] = pair


valid_decisions = {
    "group_for_leakage_prevention",
    "keep_separate",
}

unresolved = [
    {
        **pair,
        "relationship_id": key,
        "review_status": "pending",
    }
    for key, pair in current_candidates.items()
    if (
        key not in ledger
        or ledger[key].get("decision") not in valid_decisions
    )
]

write_json(
    "unresolved-family-relationships.json",
    unresolved,
)

if unresolved:
    raise RuntimeError(
        f"{len(unresolved)} relationships require review. "
        "Consolidation has not been performed."
    )



parent = {
    family["provisional_family_id"]:
        family["provisional_family_id"]
    for family in families
}


def find(identifier):
    while parent[identifier] != identifier:
        parent[identifier] = parent[parent[identifier]]
        identifier = parent[identifier]

    return identifier


def union(a, b):
    a = find(a)
    b = find(b)

    if a != b:
        first, second = sorted([a, b])
        parent[second] = first


decisions = []

for key, historical in sorted(ledger.items()):

    a = historical["family_a"]
    b = historical["family_b"]

    if key != relationship_key(a, b):
        raise ValueError(
            f"Invalid ledger relationship identifier: {key}"
        )

    if a not in parent or b not in parent:
        continue

    decision = historical["decision"]

    if decision not in valid_decisions:
        raise ValueError(
            f"Unsupported historical decision: {decision}"
        )

    if decision == "group_for_leakage_prevention":
        union(a, b)

    evidence = current_candidates.get(key)

    if evidence is None:
        evidence = historical["historical_evidence"]

    decisions.append({
        **evidence,
        "relationship_id": key,
        "decision": decision,
        "decision_status": historical["decision_status"],
        "manuscript_identity_verified": False,
        "rationale": historical["rationale"],
        "decision_origin": historical["origin"],
        "current_candidate_detected": (
            key in current_candidates
        ),
    })


components = defaultdict(list)

for family in families:
    identifier = family["provisional_family_id"]

    components[find(identifier)].append(family)


registry = []
mapping = {}


for component in components.values():

    original_ids = sorted(
        family["provisional_family_id"]
        for family in component
    )

    group_id = hashlib.sha256(
        "\n".join(original_ids).encode("utf-8")
    ).hexdigest()

    versions = [
        version
        for family in component
        for version in family["versions"]
    ]

    titles = sorted({
        version["title"]
        for version in versions
    })

    registry.append({
        "leakage_group_id": group_id,
        "original_family_ids": original_ids,
        "original_family_count": len(original_ids),
        "titles": titles,
        "version_count": len(versions),
        "versions": versions,
        "identity_verified": False,
        "canonical_document_id": None,
        "canonical_selection_status": "pending",
    })

    for identifier in original_ids:
        mapping[identifier] = group_id


review_queue = []

for pair in within:

    if pair["body_similarity"] >= 0.35:
        continue

    review_queue.append({
        **pair,
        "review_reason": "low_within_family_similarity",
        "review_status": "pending",
        "automatic_split": False,
    })


registry.sort(
    key=lambda group: (
        -group["version_count"],
        group["titles"][0].casefold(),
    )
)


summary = {
    "registry_version": "1.1-provisional",
    "original_title_based_families": len(families),
    "candidate_relationships": len(candidates),
    "historical_decisions": len(ledger),
    "active_decisions": len(decisions),
    "unresolved_candidate_relationships": len(unresolved),
    "applied_leakage_grouping_decisions": sum(
        d["decision"] == "group_for_leakage_prevention"
        for d in decisions
    ),
    "retained_historical_grouping_decisions": sum(
        d["decision"] == "group_for_leakage_prevention"
        and not d["current_candidate_detected"]
        for d in decisions
    ),
    "consolidated_leakage_groups": len(registry),
    "group_count_reduction": len(families) - len(registry),
    "eligible_document_records": sum(
        group["version_count"]
        for group in registry
    ),
    "low_similarity_pairs_requiring_review":
        len(review_queue),
    "automatic_family_splits": 0,
    "canonical_documents_selected": 0,
    "manuscript_identity_verified": False,
    "confirmatory_sample_selected": False,
}


write_json(
    "family-consolidation-decisions.json",
    decisions,
)

write_json(
    "consolidated-family-registry.json",
    registry,
)

write_json(
    "family-to-leakage-group.json",
    mapping,
)

write_json(
    "within-family-review-queue.json",
    review_queue,
)

write_json(
    "family-consolidation-audit.json",
    summary,
)


print(json.dumps(summary, indent=2))

print("\nConsolidated cross-title groups:\n")

for group in registry:

    if group["original_family_count"] == 1:
        continue

    print(f'Versions: {group["version_count"]}')

    for title in group["titles"]:
        print(f"  {title}")

    print()
