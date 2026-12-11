"""Compare independent and factorized epistemic reconstruction."""

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

OUTPUT = BASE / "factorized-comparison-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

INDEPENDENT = {}
FACTORIZED = {}
MANIFESTS = {}


def read(path):
    return json.loads(path.read_text())


def model_name(manifest):
    return manifest["engine"]["model"]


# Recover independent terminology classifications.

for path in sorted(
    (BASE / "terminology-controls-v1").glob(
        "*/results.json"
    )
):

    manifest = read(path.parent / "run-manifest.json")
    model = model_name(manifest)

    assert model not in INDEPENDENT

    INDEPENDENT[model] = {
        r["case_id"]: r
        for r in read(path)
    }

    MANIFESTS[f"independent-terminology:{model}"] = (
        manifest
    )


# Add independent illustration classifications.

for path in sorted(
    (BASE / "contrastive-benchmark-v1").glob(
        "*/results.json"
    )
):

    manifest = read(path.parent / "run-manifest.json")

    if manifest["architecture"] != "independent":
        continue

    model = model_name(manifest)

    assert model in INDEPENDENT

    for record in read(path):

        if record["family"] != "illustration":
            continue

        case_id = record["case_id"]

        assert case_id not in INDEPENDENT[model]

        INDEPENDENT[model][case_id] = {
            **record,
            "correct": record["category_correct"],
        }

    MANIFESTS[f"independent-illustration:{model}"] = (
        manifest
    )


# Recover completed factorized runs.

for path in sorted(
    (BASE / "factorized-controls-v1").glob(
        "*/full/results.json"
    )
):

    manifest = read(
        path.parent.parent / "run-manifest.json"
    )

    model = model_name(manifest)

    assert model not in FACTORIZED

    records = read(path)

    assert len(records) == 95

    FACTORIZED[model] = {
        "run": path.parent.parent.name,
        "records": {
            r["case_id"]: r
            for r in records
        },
        "cost": read(path.parent / "cost.json"),
    }

    MANIFESTS[f"factorized:{model}"] = manifest


summary = {}
case_results = []


def invariance(records):

    groups = defaultdict(list)

    for record in records:

        if (
            record["expected_category"]
            != "computational_result"
        ):
            continue

        if record["case_id"].startswith("illustration-"):
            continue

        proposition = record["claim"]["proposition"]

        groups[proposition].append(
            record["predicted_category"]
        )

    agreements = 0
    comparisons = 0

    for predictions in groups.values():

        for i, first in enumerate(predictions):

            for second in predictions[i+1:]:

                comparisons += 1
                agreements += first == second

    return {
        "agreements": agreements,
        "comparisons": comparisons,
        "invariance": (
            agreements / comparisons
            if comparisons else None
        ),
    }


for model, factorized in sorted(FACTORIZED.items()):

    before = INDEPENDENT[model]
    after = factorized["records"]

    assert len(before) == 95
    assert set(before) == set(after)

    transitions = Counter()
    groups = defaultdict(list)

    for case_id in sorted(before):

        a = before[case_id]
        b = after[case_id]

        assert a["claim"] == b["claim"]
        assert a["passages"] == b["passages"]
        assert (
            a["expected_category"]
            == b["expected_category"]
        )

        transition = {
            (False, False): "both_incorrect",
            (False, True): "corrected",
            (True, False): "regressed",
            (True, True): "both_correct",
        }[bool(a["correct"]), bool(b["correct"])]

        transitions[transition] += 1

        record = {
            "model": model,
            "case_id": case_id,
            "expected_category": b["expected_category"],
            "independent_category": a["predicted_category"],
            "factorized_category": b["predicted_category"],
            "independent_correct": a["correct"],
            "factorized_correct": b["correct"],
            "transition": transition,
            "properties": b["properties"],
        }

        case_results.append(record)

        groups["all"].append(record)

        groups[
            "category:" + b["expected_category"]
        ].append(record)

        groups[
            "family:" + b["control_family"]
        ].append(record)

    scores = {}

    print("\nMODEL:", model)
    print("RUN:", factorized["run"])

    for group, records in sorted(groups.items()):

        old = sum(
            r["independent_correct"]
            for r in records
        )

        new = sum(
            r["factorized_correct"]
            for r in records
        )

        scores[group] = {
            "cases": len(records),
            "independent_correct": old,
            "factorized_correct": new,
            "accuracy_difference": (
                (new - old) / len(records)
            ),
        }

        print(
            f"{group:<35}"
            f"{old:>3}/{len(records)} -> "
            f"{new:>3}/{len(records)}"
        )

    summary[model] = {
        "run": factorized["run"],
        "scores": scores,
        "transitions": dict(transitions),
        "independent_invariance": invariance(
            before.values()
        ),
        "factorized_invariance": invariance(
            after.values()
        ),
        "factorized_cost": factorized["cost"],
    }

    print("\nTRANSITIONS")
    print(json.dumps(dict(transitions), indent=2))

    print("\nINVARIANCE")
    print(
        "Independent:",
        summary[model]["independent_invariance"]
    )
    print(
        "Factorized:",
        summary[model]["factorized_invariance"]
    )

    print("\nCOST")
    print(json.dumps(factorized["cost"], indent=2))


for filename, value in (
    ("summary.json", summary),
    ("case-level-results.json", case_results),
    ("source-manifests.json", MANIFESTS),
):

    (OUTPUT / filename).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", OUTPUT)
