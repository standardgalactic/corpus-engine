#!/usr/bin/env python3

import hashlib
import json

from collections import defaultdict
from pathlib import Path


ROOT = (
    Path(__file__).resolve().parent
    / "experiments"
    / "representational-sufficiency"
    / "inventory-v2"
)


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


# Guard against silently incorporating additional
# relationships from a subsequent analytical run.

assert len(candidates) == 8, (
    "Candidate population has changed; review required."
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

for pair in candidates:

    union(
        pair["family_a"],
        pair["family_b"],
    )

    decisions.append({
        **pair,
        "decision": "group_for_leakage_prevention",
        "decision_status": "provisional",
        "manuscript_identity_verified": False,
        "rationale": (
            "Title and lexical continuity suggest "
            "retitling or substantial revision. "
            "Conservative grouping prevents related "
            "documents entering independent folds."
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
    "registry_version": "1.0-provisional",
    "original_title_based_families": len(families),
    "candidate_relationships": len(candidates),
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
