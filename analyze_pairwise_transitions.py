"""Compare joint and elementary evidence classifications."""

import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "pairwise-evidence-pilot-v1/0d34bb8bb9d46475"
)

records = json.loads(
    (ROOT / "pairwise-results.json").read_text()
)

valid = [
    r for r in records
    if r["status"] == "ok"
]

LABELS = (
    "supports",
    "qualifies",
    "contradicts",
    "contextual",
    "unrelated",
    "undetermined",
)

EVIDENTIAL = {
    "supports",
    "qualifies",
    "contradicts",
}


def confusion(field):
    counts = Counter(
        (
            r[field] or "not_selected",
            r["relationship"],
        )
        for r in valid
    )

    rows = sorted({
        key[0] for key in counts
    })

    print("\n" + field.upper())

    print(
        f"{'Joint output':<16}"
        + "".join(
            f"{label:>15}"
            for label in LABELS
        )
    )

    for row in rows:
        print(
            f"{row:<16}"
            + "".join(
                f"{counts[row, label]:>15}"
                for label in LABELS
            )
        )

    return [
        {
            "joint_relationship": a,
            "elementary_relationship": b,
            "count": count,
        }
        for (a, b), count in sorted(
            counts.items()
        )
    ]


summary = {
    "total_pairs": len(records),
    "valid_pairs": len(valid),
    "original_confusion": confusion(
        "original_relationship"
    ),
    "revised_confusion": confusion(
        "revised_relationship"
    ),
}

groups = defaultdict(list)

for record in valid:

    original = (
        record["original_relationship"]
        is not None
    )

    revised = (
        record["revised_relationship"]
        is not None
    )

    if original and revised:
        group = "retained"

    elif original:
        group = "withdrawn"

    elif revised:
        group = "introduced"

    else:
        group = "never_selected"

    groups[group].append(record)

summary["pair_transitions"] = {}

print("\nELEMENTARY CLASSIFICATION BY PAIR TRANSITION")

for group, subset in sorted(groups.items()):

    counts = Counter(
        r["relationship"] for r in subset
    )

    evidential = sum(
        counts[label]
        for label in EVIDENTIAL
    )

    result = {
        "pairs": len(subset),
        "relationships": dict(counts),
        "evidential_pairs": evidential,
        "evidential_fraction": (
            evidential / len(subset)
        ),
        "authorial_evidential_pairs": sum(
            r["relationship"] in EVIDENTIAL
            and r["source_class"] == "authorial"
            for r in subset
        ),
        "generated_evidential_pairs": sum(
            r["relationship"] in EVIDENTIAL
            and r["source_class"] == "generated"
            for r in subset
        ),
    }

    summary["pair_transitions"][group] = result

    print(
        f"\n{group}: "
        f"{evidential}/{len(subset)} "
        f"({100 * evidential / len(subset):.2f}%)"
    )

    print(dict(counts))


# Measure expression at the claim level.

claims = defaultdict(list)

for record in records:
    claims[record["claim_id"]].append(record)

claim_results = []

for claim_id, subset in claims.items():

    usable = [
        r for r in subset
        if r["status"] == "ok"
    ]

    claim_results.append({
        "claim_id": claim_id,
        "document_id": subset[0]["document_id"],
        "stage": subset[0]["stage"],
        "transition": subset[0]["transition"],
        "complete_classification": (
            len(usable) == len(subset)
        ),
        "original_nonempty": any(
            r["original_relationship"] is not None
            for r in subset
        ),
        "revised_nonempty": any(
            r["revised_relationship"] is not None
            for r in subset
        ),
        "elementary_evidential": any(
            r["relationship"] in EVIDENTIAL
            for r in usable
        ),
        "elementary_support": any(
            r["relationship"] == "supports"
            for r in usable
        ),
        "elementary_qualification": any(
            r["relationship"] == "qualifies"
            for r in usable
        ),
        "elementary_contradiction": any(
            r["relationship"] == "contradicts"
            for r in usable
        ),
    })

complete = [
    r for r in claim_results
    if r["complete_classification"]
]

summary["claim_level"] = {}

print("\nCLAIM-LEVEL EXPRESSION")

for transition in sorted({
    r["transition"] for r in complete
}):

    subset = [
        r for r in complete
        if r["transition"] == transition
    ]

    result = {
        "claims": len(subset),
        "elementary_evidential": sum(
            r["elementary_evidential"]
            for r in subset
        ),
        "elementary_support": sum(
            r["elementary_support"]
            for r in subset
        ),
        "elementary_qualification": sum(
            r["elementary_qualification"]
            for r in subset
        ),
        "elementary_contradiction": sum(
            r["elementary_contradiction"]
            for r in subset
        ),
    }

    summary["claim_level"][transition] = result

    print(transition, result)

for filename, data in (
    ("transition-analysis.json", summary),
    ("claim-level-analysis.json", claim_results),
):
    (ROOT / filename).write_text(
        json.dumps(data, indent=2) + "\n"
    )

print("\nOutput:", ROOT)
