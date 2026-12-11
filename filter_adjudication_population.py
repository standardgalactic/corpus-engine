"""Construct an admissibility-filtered analytical population."""

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

from corpus_engine.epistemic.validation import (
    validate_claim,
)

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "pairwise-evidence-pilot-v1/0d34bb8bb9d46475/"
    "warrant-adjudication-v1/"
    "runs/9bb0ed17884b6b95/full"
)

SOURCE = ROOT / "adjudication-results.json"

OUTPUT = ROOT / "admissibility-filtered-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

records = json.loads(SOURCE.read_text())

accepted = []
excluded = []

for record in records:

    validation = validate_claim(
        record["original_claim"]
    )

    if validation["admissible"]:
        accepted.append(record)

    else:
        excluded.append({
            **record,
            "admissibility_validation": validation,
        })


def summarize(records):

    groups = defaultdict(list)

    for record in records:
        groups[
            record["condition"],
            record["dimension"],
        ].append(record)

    summary = {}

    for (condition, dimension), subset in sorted(
        groups.items()
    ):

        valid = [
            r for r in subset
            if r["status"] == "ok"
        ]

        summary.setdefault(
            condition, {}
        )[dimension] = {
            "records": len(subset),
            "valid": len(valid),
            "judgements": dict(Counter(
                r["judgement"] for r in valid
            )),
            "statuses": dict(Counter(
                r["status"] for r in subset
            )),
        }

    return summary


indexed = {
    (
        r["claim_id"],
        r["condition"],
        r["dimension"],
    ): r
    for r in accepted
}

claim_ids = sorted({
    r["claim_id"] for r in accepted
})

contrasts = []

for first, second in (
    ("W1", "W2"),
    ("W1", "W3"),
    ("W1", "W4"),
    ("W2", "W4"),
):

    for dimension in (
        "content",
        "stance",
        "warrant",
    ):

        paired = []

        for claim_id in claim_ids:

            a = indexed.get(
                (claim_id, first, dimension)
            )

            b = indexed.get(
                (claim_id, second, dimension)
            )

            if a is None or b is None:
                continue

            if (
                a["status"] != "ok"
                or b["status"] != "ok"
            ):
                continue

            paired.append((a, b))

        changed = [
            (a, b)
            for a, b in paired
            if a["passage_ids"] != b["passage_ids"]
        ]

        agreements = sum(
            a["judgement"] == b["judgement"]
            for a, b in changed
        )

        transitions = Counter(
            (a["judgement"], b["judgement"])
            for a, b in changed
        )

        contrasts.append({
            "first": first,
            "second": second,
            "dimension": dimension,
            "common_claims": len(paired),
            "changed_evidence_claims": len(changed),
            "agreement": (
                agreements / len(changed)
                if changed else None
            ),
            "transitions": [
                {
                    "from": a,
                    "to": b,
                    "count": count,
                }
                for (a, b), count
                in sorted(transitions.items())
            ],
        })


summary = {
    "original_records": len(records),
    "accepted_records": len(accepted),
    "excluded_records": len(excluded),
    "original_claims": len({
        r["claim_id"] for r in records
    }),
    "accepted_claims": len(claim_ids),
    "excluded_claims": len({
        r["claim_id"] for r in excluded
    }),
    "new_inference_requests": 0,
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
}

for filename, data in (
    ("accepted-results.json", accepted),
    ("excluded-results.json", excluded),
    ("filter-summary.json", summary),
    ("adjudication-summary.json", summarize(accepted)),
    ("paired-contrasts.json", contrasts),
):

    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print(json.dumps(summary, indent=2))

print("\nCORRECTED CONTRASTS")

for contrast in contrasts:

    print(
        contrast["first"],
        "->",
        contrast["second"],
        contrast["dimension"],
        "n =", contrast["changed_evidence_claims"],
        "agreement =", contrast["agreement"],
    )

print("\nOutput:", OUTPUT)
