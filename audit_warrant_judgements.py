"""Inspect persistent stance and warrant disagreements."""

import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "pairwise-evidence-pilot-v1/0d34bb8bb9d46475/"
    "warrant-adjudication-v1"
)

RUN = ROOT / "runs/9bb0ed17884b6b95/full"

results = json.loads(
    (RUN / "adjudication-results.json").read_text()
)

bundles = json.loads(
    (ROOT / "evidence-bundles.json").read_text()
)

registry = {
    p["passage_id"]: p
    for bundle in bundles
    for p in bundle["all_candidates"]
}

groups = defaultdict(list)

for record in results:
    if record["status"] == "ok":
        groups[
            record["claim_id"],
            record["dimension"]
        ].append(record)

diagnostics = []

for (claim_id, dimension), subset in sorted(
    groups.items()
):

    if dimension not in {"stance", "warrant"}:
        continue

    judgements = {
        r["condition"]: r["judgement"]
        for r in subset
    }

    target = (
        "reversed"
        if dimension == "stance"
        else "understated"
    )

    if target not in judgements.values():
        continue

    first = subset[0]

    diagnostics.append({
        "claim_id": claim_id,
        "document_id": first["document_id"],
        "stage": first["stage"],
        "arm": first["arm"],
        "dimension": dimension,
        "original_claim": first["original_claim"],
        "judgements": judgements,
        "persistent_across_available_conditions": (
            len(judgements) >= 2
            and all(
                j == target
                for j in judgements.values()
            )
        ),
        "evidence_by_condition": {
            r["condition"]: [
                registry[p]
                for p in r["passage_ids"]
            ]
            for r in subset
        },
    })

summary = {}

for dimension in ("stance", "warrant"):

    subset = [
        r for r in diagnostics
        if r["dimension"] == dimension
    ]

    summary[dimension] = {
        "flagged_claims": len(subset),
        "persistent": sum(
            r["persistent_across_available_conditions"]
            for r in subset
        ),
        "original_stances": dict(Counter(
            r["original_claim"]["stance"]
            for r in subset
        )),
        "original_epistemic_statuses": dict(Counter(
            r["original_claim"]["epistemic_status"]
            for r in subset
        )),
        "by_stage": dict(Counter(
            r["stage"] for r in subset
        )),
        "by_document": dict(Counter(
            r["document_id"] for r in subset
        )),
    }

(RUN / "warrant-diagnostics.json").write_text(
    json.dumps(
        diagnostics,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
)

(RUN / "warrant-diagnostic-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))

print("\nEXAMPLE FLAGGED PROPOSITIONS")

for dimension in ("stance", "warrant"):

    subset = [
        r for r in diagnostics
        if r["dimension"] == dimension
    ]

    for record in subset[:5]:

        print("\nDimension:", dimension)
        print("Stage:", record["stage"])
        print("Claim:", record["original_claim"])
        print("Judgements:", record["judgements"])

        passages = record[
            "evidence_by_condition"
        ].get("W1", [])

        for passage in passages[:2]:
            print("\nPassage:")
            print(passage["text"])

print("\nOutput:", RUN)
