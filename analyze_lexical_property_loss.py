"""Localize elementary errors concealed by category projection."""

import json
from pathlib import Path
from collections import Counter

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

LEXICAL = (
    BASE
    / "lexical-reconstruction-v1"
    / "9790b8aeb28f540e"
    / "full"
    / "results.json"
)

ORIGINAL = (
    BASE
    / "provenance-benchmark-v1"
    / "70518601f7cc8245"
    / "full"
    / "results.json"
)

ORACLE = (
    BASE
    / "localization-controls-v1"
    / "46fa72569a908e4b"
    / "full"
    / "results.json"
)

records = json.loads(LEXICAL.read_text())

originals = {
    r["case_id"]: r
    for r in json.loads(ORIGINAL.read_text())
}

oracles = {
    r["original_case_id"]: r
    for r in json.loads(ORACLE.read_text())
    if r["condition"] == "O2"
}

output = {}

for method in ("word", "character"):

    selected = [
        r for r in records
        if r["method"] == method
    ]

    errors = Counter()
    concealed = Counter()
    transitions = Counter()
    elementary_changes = Counter()
    details = []

    for record in selected:

        original = originals[record["case_id"]]
        oracle = oracles[record["case_id"]]

        assert (
            original["expected_properties"]
            == record["expected_properties"]
        )

        for name, expected in (
            record["expected_properties"].items()
        ):

            before = original["properties"][name]
            after = record["properties"][name]

            elementary_changes[
                (before == expected, after == expected)
            ] += 1

            if after == expected:
                continue

            errors[name] += 1

            transitions[
                (name, expected, after)
            ] += 1

            if record["category_correct"]:
                concealed[name] += 1

            details.append({
                "case_id": record["case_id"],
                "family": record["family"],
                "property": name,
                "expected": expected,
                "original_value": before,
                "localized_value": after,
                "oracle_value": oracle["properties"][name],
                "category_correct": record["category_correct"],
                "target": record["claim"]["proposition"],
                "localized_evidence": record["passages"],
                "oracle_evidence": oracle["passages"],
            })

    summary = {
        "cases": len(selected),
        "elementary_errors": sum(errors.values()),
        "concealed_errors": sum(concealed.values()),
        "errors_by_property": dict(errors),
        "concealed_by_property": dict(concealed),
        "corrected_properties": elementary_changes[
            (False, True)
        ],
        "regressed_properties": elementary_changes[
            (True, False)
        ],
        "persisting_errors": elementary_changes[
            (False, False)
        ],
        "transitions": [
            {
                "property": name,
                "expected": expected,
                "observed": observed,
                "count": count,
            }
            for (name, expected, observed), count
            in transitions.most_common()
        ],
    }

    output[method] = {
        "summary": summary,
        "errors": details,
    }

    print("\nMETHOD:", method)
    print(json.dumps(summary, indent=2))

    print("\nREPRESENTATIVE ERRORS")

    seen = set()

    for error in details:

        key = (
            error["family"],
            error["property"],
            error["expected"],
            error["localized_value"],
        )

        if key in seen:
            continue

        seen.add(key)

        print("\nCASE:", error["case_id"])
        print("TARGET:", error["target"])
        print("PROPERTY:", error["property"])
        print("EXPECTED:", error["expected"])
        print("ORIGINAL:", error["original_value"])
        print("LOCALIZED:", error["localized_value"])
        print("ORACLE:", error["oracle_value"])
        print(
            "CATEGORY CORRECT:",
            error["category_correct"],
        )
        print(
            "SELECTED EVIDENCE:",
            error["localized_evidence"][0]["text"],
        )
        print(
            "ORACLE EVIDENCE:",
            error["oracle_evidence"][0]["text"],
        )

destination = LEXICAL.parent / "property-loss-analysis.json"

destination.write_text(
    json.dumps(
        output,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
)

print("\nOutput:", destination)
