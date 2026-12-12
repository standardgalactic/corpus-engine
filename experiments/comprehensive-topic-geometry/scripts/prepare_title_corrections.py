#!/usr/bin/env python3

import json
import unicodedata

from pathlib import Path
from collections import defaultdict

HOME = Path.home()

BASE = (
    HOME / "corpus-engine"
    / "experiments/comprehensive-topic-geometry"
)

CHRON = (
    HOME / "corpus-inventory/chronology"
)

def normalize(s):
    return " ".join(
        unicodedata.normalize("NFKC", s or "").split()
    )

EXACT = {
    "THE INCOHERENCE Written by":
        "The Incoherence",

    "DIP OF THE HORIZON screenplay by":
        "Dip of the Horizon",

    "T HE T OPOLOGY OF I NTENTION Process-Based "
    "Identity and the Geometric Binding of the Self":
        "The Topology of Intention: Process-Based "
        "Identity and the Geometric Binding of the Self",

    "C ONSTRAINT-F IRST T OPOLOGY: Foam "
    "Cobordisms, Nilpotent Transport, and Immersed "
    "Singularities as Admissibility Geometry":
        "Constraint-First Topology: Foam Cobordisms, "
        "Nilpotent Transport, and Immersed Singularities "
        "as Admissibility Geometry",

    "P REFERENCE F IELDS ON S EMANTIC M "
    "ANIFOLDS Directional Constraints, Spectral "
    "Admissibility, and Random Geometric Graph Structure":
        "Preference Fields on Semantic Manifolds: "
        "Directional Constraints, Spectral Admissibility, "
        "and Random Geometric Graph Structure",

    "WORKING TITLE Rebel Without a Cost Contribution, "
    "Recognition, and Authority Without Conversion":
        "Rebel Without a Cost: Contribution, Recognition, "
        "and Authority Without Conversion",

    "2834 Constraint, Projection, and Reachability "
    "1520A Geometric Theory of Cognition, Meaning, "
    "and Complex Systems":
        "Constraint, Projection, and Reachability: "
        "A Geometric Theory of Cognition, Meaning, "
        "and Complex Systems",

    "S ELECTION W ITHOUT D ESIGN Flyxion "
    "S ELECTION W ITHOUT D ESIGN Constraint, "
    "Projection, and the Geometry of the Unseen":
        "Selection Without Design: Constraint, "
        "Projection, and the Geometry of the Unseen",

    "Synthetic Grounding in Virtual Domains 1 "
    "Synthetic Grounding in Virtual Domains: "
    "Constraint, Collapse, and the End of Input":
        "Synthetic Grounding in Virtual Domains: "
        "Constraint, Collapse, and the End of Input",

    "The Author as Customer Flyxion "
    "The Author as Customer Vanity Publishing "
    "and the Structural Inversion of the Press":
        "The Author as Customer: Vanity Publishing "
        "and the Structural Inversion of the Press",

    "The Author as Customer Flyxion "
    "The Author as Customer Vanity Publishing, "
    "Advertising Platforms, and the Sale of Entry "
    "into Imagined Opportunity":
        "The Author as Customer: Vanity Publishing, "
        "Advertising Platforms, and the Sale of Entry "
        "into Imagined Opportunity",

    "The Flyxion Dependency Atlas Definitions, "
    "Theorems, Machinery, Applications, and "
    "Equivalence Candidates Across the Corpus":
        "The Flyxion Dependency Atlas: Definitions, "
        "Theorems, Machinery, Applications, and "
        "Equivalence Candidates Across the Corpus",

    "The Geometry of What Is Learned 1 "
    "The Geometry of What Is Learned: Realization "
    "Maps, Fiber Structure, and the Semantic Manifold":
        "The Geometry of What Is Learned: Realization "
        "Maps, Fiber Structure, and the Semantic Manifold",

    "accounting-traps-summary":
        "Accounting Traps Summary",

    "anti-admissibility-proof":
        "Anti-Admissibility Proof",

    "arabglish-cheatsheet-c835a0af8145":
        "Arabglish Cheatsheet",

    "cubic-rhombus-comic":
        "Cubic Rhombus Comic",

    "entropic-redshift-supplement":
        "Entropic Redshift Supplement",

    "extending-aphantasia-essay":
        "Extending Aphantasia",

    "meta_ontological_reproduction":
        "Meta-Ontological Reproduction",

    "nine_parsecs":
        "Nine Parsecs",

    "principia_ratio":
        "Principia Ratio",

    "principia_ratio_entropica":
        "Principia Ratio Entropica",
}

for number, roman in enumerate(
    ("II", "III", "IV", "V", "VI"), 2
):
    EXACT[f"principia_ratio_entropica_vol{number}"] = (
        f"Principia Ratio Entropica, Volume {roman}"
    )

EXACT = {
    normalize(k): v
    for k, v in EXACT.items()
}

# Additional narrowly scoped rules for formatting
# variations of titles explicitly identified for repair.

def corrected(title):

    title = normalize(title)

    if title in EXACT:
        return EXACT[title]

    if title.startswith(
        "Representation Without Faithfulness"
    ) and "\\" in title:

        return (
            "Representation Without Faithfulness: "
            "Projection Failure, Distinction "
            "Preservation, and the Geometry of Explanation"
        )

    if title.startswith(
        "Semantic Infrastructure Constraint, "
        "Projection, and Accessibility"
    ) and "Gesture" in title:

        return (
            "Semantic Infrastructure: Constraint, "
            "Projection, and Accessibility Across "
            "Computation, Cognition, and Cosmology"
        )

    return None

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

sources = {
    "artifact": (
        CHRON / "derived/unified-chronology-v5.jsonl"
    ),
    "chronology": (
        CHRON / "derived/augmented-chronology-v6.jsonl"
    ),
    "manuscript": (
        BASE / "registry/manuscripts-v3.jsonl"
    ),
}

corrections = {}
matched = set()

for layer, path in sources.items():

    for record in read_jsonl(path):

        old = normalize(record.get("title"))
        new = corrected(old)

        if not new or old == new:
            continue

        matched.add(old)

        entry = corrections.setdefault(old, {
            "original_title": old,
            "corrected_title": new,
            "decision_basis":
                "authorial_title_metadata_repair",
            "preserve_artifact_identity": True,
            "preserve_manuscript_identity": True,
            "preserve_selected_text": True,
            "occurrences": [],
        })

        entry["occurrences"].append({
            "layer": layer,
            "artifact_id": record.get("artifact_id"),
            "artifact_ids": record.get("artifact_ids", []),
            "manuscript_id": record.get("manuscript_id"),
        })

# Detect prospective title collisions without merging.

groups = defaultdict(list)

for r in read_jsonl(sources["manuscript"]):

    title = normalize(r.get("title"))
    new = corrected(title) or title

    groups[normalize(new).casefold()].append({
        "manuscript_id": r["manuscript_id"],
        "original_title": title,
        "prospective_title": new,
        "text_sha256": (
            r.get("selected") or {}
        ).get("text_sha256"),
    })

collisions = [
    group for group in groups.values()
    if len(group) > 1
    and any(
        r["original_title"] != r["prospective_title"]
        for r in group
    )
]

output = BASE / "registry/title-review"
output.mkdir(parents=True, exist_ok=True)

ledger = output / "proposed-title-corrections.jsonl"

with ledger.open("w", encoding="utf-8") as f:
    for entry in corrections.values():
        f.write(
            json.dumps(entry, ensure_ascii=False) + "\n"
        )

(output / "prospective-title-collisions.json").write_text(
    json.dumps(
        collisions,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

print("Matched title corrections:", len(corrections))
print("Affected records:", sum(
    len(r["occurrences"])
    for r in corrections.values()
))
print("Prospective collisions:", len(collisions))

for old, entry in sorted(corrections.items()):
    print()
    print("OLD:", old)
    print("NEW:", entry["corrected_title"])

print("\nUnmatched exact correction rules:")

for title in sorted(set(EXACT) - matched):
    print(title)

print("\nProspective collisions:")

for group in collisions:
    print(json.dumps(
        group, ensure_ascii=False, indent=2
    ))

print("\nProposed ledger:", ledger)
