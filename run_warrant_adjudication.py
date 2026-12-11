"""Evaluate content, stance, and warrant across evidence conditions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from corpus_engine.epistemic.adjudication import (
    WarrantAdjudicator,
    DIMENSIONS,
    fingerprint,
)


ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "pairwise-evidence-pilot-v1/0d34bb8bb9d46475/"
    "warrant-adjudication-v1"
)

bundles = json.loads(
    (ROOT / "evidence-bundles.json").read_text()
)

CONDITIONS = ("W1", "W2", "W3", "W4")

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="granite4.1:3b",
)

parser.add_argument(
    "--limit",
    type=int,
    default=None,
)

args = parser.parse_args()

assert args.limit is None or args.limit > 0


def write_json(path, value):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(path)


def get_passages(bundle, condition):

    candidates = bundle["all_candidates"]

    if condition == "W1":
        return [
            p for p in candidates
            if p["source_class"] == "authorial"
        ]

    if condition == "W2":
        selected = {
            p["passage_id"]
            for p in bundle["authorial_evidence"]
        }

        return [
            p for p in candidates
            if p["passage_id"] in selected
        ]

    if condition == "W3":
        return [
            p for p in candidates
            if p["source_class"] == "generated"
        ]

    if condition == "W4":
        return candidates

    raise ValueError(condition)


adjudicator = WarrantAdjudicator(
    model=args.model,
)

identity = {
    "version": "warrant-population-v1",
    "adjudicator": adjudicator.identity,
    "bundles_sha256": fingerprint(bundles),
    "conditions": CONDITIONS,
    "dimensions": list(DIMENSIONS),
}

run_identity = fingerprint(identity)

OUTPUT = ROOT / "runs" / run_identity[:16]

write_json(
    OUTPUT / "run-manifest.json",
    {
        **identity,
        "run_identity": run_identity,
    },
)

if args.limit is not None:
    bundles = bundles[:args.limit]

total = (
    len(bundles)
    * len(CONDITIONS)
    * len(DIMENSIONS)
)

results = []

for bundle in bundles:

    claim = bundle["original_claim"]

    for condition in CONDITIONS:

        passages = get_passages(
            bundle,
            condition,
        )

        passage_ids = [
            p["passage_id"]
            for p in passages
        ]

        for dimension in DIMENSIONS:

            evaluation_id = fingerprint({
                "claim_id": bundle["claim_id"],
                "dimension": dimension,
                "passage_ids": passage_ids,
            })

            checkpoint = (
                OUTPUT / "completed"
                / f"{evaluation_id}.json"
            )

            # Identical evidence conditions reuse
            # the same adjudication.

            if checkpoint.exists():

                result = json.loads(
                    checkpoint.read_text()
                )

                assert (
                    result["run_identity"]
                    == run_identity
                )

            else:

                try:
                    judgement = adjudicator.adjudicate(
                        claim,
                        passages,
                        dimension,
                    )

                except Exception as exc:
                    judgement = {
                        "status": "request_failed",
                        "error": repr(exc),
                    }

                result = {
                    "run_identity": run_identity,
                    "evaluation_id": evaluation_id,
                    "claim_id": bundle["claim_id"],
                    "dimension": dimension,
                    "passage_ids": passage_ids,
                    **judgement,
                }

                write_json(
                    checkpoint,
                    result,
                )

            record = {
                **result,
                "condition": condition,
                "document_id": bundle["document_id"],
                "stage": bundle["stage"],
                "arm": bundle["arm"],
                "transition": bundle["transition"],
                "original_claim": claim,
                "passage_count": len(passages),
                "authorial_count": sum(
                    p["source_class"] == "authorial"
                    for p in passages
                ),
                "generated_count": sum(
                    p["source_class"] == "generated"
                    for p in passages
                ),
            }

            results.append(record)

            print(
                f"{len(results):>4}/{total} | "
                f"{condition} | "
                f"{dimension:<8} | "
                f"{record.get('judgement') or record['status']}",
                flush=True,
            )


groups = defaultdict(list)

for record in results:
    groups[
        record["condition"],
        record["dimension"]
    ].append(record)

summary = {}

print("\nADJUDICATION SUMMARY")

for (condition, dimension), subset in sorted(
    groups.items()
):

    valid = [
        r for r in subset
        if r["status"] == "ok"
    ]

    counts = Counter(
        r["judgement"] for r in valid
    )

    result = {
        "claims": len(subset),
        "valid": len(valid),
        "statuses": dict(Counter(
            r["status"] for r in subset
        )),
        "judgements": dict(counts),
    }

    summary.setdefault(
        condition, {}
    )[dimension] = result

    print(
        condition,
        dimension,
        f"{len(valid)}/{len(subset)}",
        dict(counts),
    )


# Compare only claims evaluated successfully
# under both conditions.

indexed = {
    (
        r["claim_id"],
        r["condition"],
        r["dimension"],
    ): r
    for r in results
}

contrasts = []

for first, second in (
    ("W1", "W2"),
    ("W1", "W3"),
    ("W1", "W4"),
    ("W2", "W4"),
):

    for dimension in DIMENSIONS:

        paired = []

        for bundle in bundles:

            claim_id = bundle["claim_id"]

            a = indexed[
                claim_id, first, dimension
            ]

            b = indexed[
                claim_id, second, dimension
            ]

            if (
                a["status"] != "ok"
                or b["status"] != "ok"
            ):
                continue

            paired.append((a, b))

        changed_evidence = [
            (a, b)
            for a, b in paired
            if a["passage_ids"] != b["passage_ids"]
        ]

        transitions = Counter(
            (a["judgement"], b["judgement"])
            for a, b in changed_evidence
        )

        agreements = sum(
            a["judgement"] == b["judgement"]
            for a, b in changed_evidence
        )

        contrast = {
            "first": first,
            "second": second,
            "dimension": dimension,
            "common_claims": len(paired),
            "identical_evidence_claims": (
                len(paired) - len(changed_evidence)
            ),
            "changed_evidence_claims": len(
                changed_evidence
            ),
            "agreement_when_evidence_changes": (
                agreements / len(changed_evidence)
                if changed_evidence
                else None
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
        }

        contrasts.append(contrast)

        print(
            f"\n{first} -> {second} | "
            f"{dimension} | "
            f"changed evidence n={len(changed_evidence)}"
        )

        print(dict(transitions))


destination = OUTPUT / (
    "full"
    if args.limit is None
    else f"pilot-{args.limit}"
)

write_json(
    destination / "adjudication-results.json",
    results,
)

write_json(
    destination / "adjudication-summary.json",
    summary,
)

write_json(
    destination / "paired-contrasts.json",
    contrasts,
)

print("\nOutput:", destination)
