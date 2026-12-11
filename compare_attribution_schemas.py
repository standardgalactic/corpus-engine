"""Compare evidence selections under different output schemas."""

import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "attribution"
)

OLD = ROOT / "cd72b92eb61f905b"
NEW = ROOT / "c3caf7e57d47eaef"

OUTPUT = ROOT / "schema-comparison-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load(path):
    return json.loads(path.read_text())


old = {
    r["claim_id"]: r
    for r in load(OLD / "attribution-results.json")
}

new = {
    r["claim_id"]: r
    for r in load(NEW / "attribution-results.json")
}

assert set(old) == set(new)
assert len(old) == 380


def extract(record):
    raw = json.loads(record["raw_response"])

    candidates = {
        f"P{i + 1:02d}": candidate["passage_id"]
        for i, candidate in enumerate(
            record["candidate_passages"]
        )
    }

    selections = raw["attributions"]

    assert len({
        a["passage"] for a in selections
    }) == len(selections)

    return {
        candidates[a["passage"]]: a["relationship"]
        for a in selections
    }


results = []

for claim_id in sorted(old):
    a = old[claim_id]
    b = new[claim_id]

    assert a["original_claim"] == b["original_claim"]

    assert (
        a["candidate_passages"]
        == b["candidate_passages"]
    )

    x = extract(a)
    y = extract(b)

    common = set(x) & set(y)
    union = set(x) | set(y)

    if x and y:
        transition = "selected_in_both"
    elif x:
        transition = "selection_withdrawn"
    elif y:
        transition = "selection_introduced"
    else:
        transition = "empty_in_both"

    results.append({
        "claim_id": claim_id,
        "document_id": a["document_id"],
        "stage": a["stage"],
        "arm": a["arm"],
        "proposition": a["original_claim"]["proposition"],
        "transition": transition,
        "original_selections": x,
        "revised_selections": y,
        "original_count": len(x),
        "revised_count": len(y),
        "common_passages": sorted(common),
        "withdrawn_passages": sorted(set(x) - set(y)),
        "introduced_passages": sorted(set(y) - set(x)),
        "jaccard": (
            len(common) / len(union)
            if union else None
        ),
        "relationship_agreements": sum(
            x[p] == y[p] for p in common
        ),
        "relationship_changes": [
            {
                "passage_id": p,
                "original": x[p],
                "revised": y[p],
            }
            for p in sorted(common)
            if x[p] != y[p]
        ],
        "revised_is_subset": set(y) <= set(x),
    })


def summarize(records):
    both = [
        r for r in records
        if r["transition"] == "selected_in_both"
    ]

    comparable = [
        r["jaccard"]
        for r in records
        if r["jaccard"] is not None
    ]

    common = sum(
        len(r["common_passages"])
        for r in records
    )

    agreement = sum(
        r["relationship_agreements"]
        for r in records
    )

    return {
        "claims": len(records),
        "transitions": dict(Counter(
            r["transition"] for r in records
        )),
        "original_attributions": sum(
            r["original_count"] for r in records
        ),
        "revised_attributions": sum(
            r["revised_count"] for r in records
        ),
        "common_attributions": common,
        "withdrawn_attributions": sum(
            len(r["withdrawn_passages"])
            for r in records
        ),
        "introduced_attributions": sum(
            len(r["introduced_passages"])
            for r in records
        ),
        "mean_nonempty_jaccard": (
            sum(comparable) / len(comparable)
            if comparable else None
        ),
        "mean_jaccard_when_both_select": (
            sum(r["jaccard"] for r in both) / len(both)
            if both else None
        ),
        "revised_subset_when_both_select": sum(
            r["revised_is_subset"] for r in both
        ),
        "relationship_agreement": (
            agreement / common if common else None
        ),
    }


groups = defaultdict(list)

for record in results:
    groups[record["stage"]].append(record)

summary = {
    "overall": summarize(results),
    "by_stage": {
        stage: summarize(records)
        for stage, records in sorted(groups.items())
    },
}

for filename, data in (
    ("claim-comparisons.json", results),
    ("comparison-summary.json", summary),
):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOVERALL COMPARISON")
print(json.dumps(summary["overall"], indent=2))

print("\nTRANSITIONS BY STAGE")

for stage, result in summary["by_stage"].items():
    print(stage, result["transitions"])

print("\nOutput:", OUTPUT)
