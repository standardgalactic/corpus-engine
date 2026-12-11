"""Evaluate oracle proposition-specific evidence localization."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from collections import Counter, defaultdict

from corpus_engine.epistemic.factorized import (
    FactorizedReconstructor,
    PROPERTIES,
    derive_category,
)
from corpus_engine.epistemic.classification import (
    fingerprint,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="granite4.1:3b")
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

BENCHMARK = Path(
    "benchmarks/provenance-localization-v1.json"
)

benchmark = json.loads(BENCHMARK.read_text())
cases = benchmark["cases"]

assert len(cases) == 80
assert len({c["case_id"] for c in cases}) == 80

engine = FactorizedReconstructor(model=args.model)

# Locate the corresponding original heterogeneous run.

original_runs = []

for path in sorted(
    (BASE / "provenance-benchmark-v1").glob(
        "*/full/results.json"
    )
):

    manifest = json.loads(
        (path.parent.parent / "run-manifest.json")
        .read_text()
    )

    if manifest["engine"] == engine.identity:
        original_runs.append(path)

assert len(original_runs) == 1, (
    "Expected exactly one matching original run",
    original_runs,
)

original_path = original_runs[0]

original_records = {
    r["case_id"]: r
    for r in json.loads(original_path.read_text())
}

# Verify that localization introduces no new source text.

for case in cases:

    original = original_records[
        case["original_case_id"]
    ]

    assert case["claim"] == original["claim"]

    source = original["passages"][0]["text"]
    span = case["source_span"]

    extracted = source[
        span["char_start"]:span["char_end"]
    ]

    assert extracted == case["passages"][0]["text"]

    assert hashlib.sha256(
        extracted.encode("utf-8")
    ).hexdigest() == span["sha256"]

identity = {
    "version": "localization-controls-v1",
    "engine": engine.identity,
    "benchmark_sha256": hashlib.sha256(
        BENCHMARK.read_bytes()
    ).hexdigest(),
    "original_results_sha256": hashlib.sha256(
        original_path.read_bytes()
    ).hexdigest(),
    "original_run": original_path.parent.parent.name,
    "runner_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "validation_sha256": hashlib.sha256(
        Path(
            "corpus_engine/epistemic/validation.py"
        ).read_bytes()
    ).hexdigest(),
}

run_identity = fingerprint(identity)

ROOT = (
    BASE
    / "localization-controls-v1"
    / run_identity[:16]
)


def write_json(path, value):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as handle:

        json.dump(
            value,
            handle,
            indent=2,
            ensure_ascii=False,
        )

        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    temporary.replace(path)


write_json(ROOT / "run-manifest.json", identity)
write_json(ROOT / "cases.json", cases)

if args.limit is not None:
    assert 0 < args.limit <= len(cases)

selected = (
    cases[:args.limit]
    if args.limit is not None
    else cases
)

results = []
cache_hits = 0
new_requests = 0
start = time.monotonic()

for case in selected:

    responses = {}

    for name in PROPERTIES:

        checkpoint = (
            ROOT
            / "properties"
            / case["case_id"]
            / f"{name}.json"
        )

        if checkpoint.exists():

            saved = json.loads(
                checkpoint.read_text()
            )

            assert saved["run_identity"] == run_identity
            assert saved["case_id"] == case["case_id"]
            assert saved["property_name"] == name

            response = saved["response"]
            cache_hits += 1

        else:

            response = engine.classify_property(
                case["claim"],
                case["passages"],
                name,
            )

            write_json(checkpoint, {
                "run_identity": run_identity,
                "case_id": case["case_id"],
                "property_name": name,
                "response": response,
            })

            new_requests += 1

        responses[name] = response

    complete = all(
        r["status"] == "ok"
        for r in responses.values()
    )

    properties = {
        name: (
            response.get("value")
            if response["status"] == "ok"
            else None
        )
        for name, response in responses.items()
    }

    predicted = (
        derive_category(properties)
        if complete
        else None
    )

    original = original_records[
        case["original_case_id"]
    ]

    record = {
        **case,
        "run_identity": run_identity,
        "property_results": responses,
        "properties": properties,
        "complete": complete,
        "predicted_category": predicted,
        "original_properties": original["properties"],
        "original_predicted_category": (
            original["predicted_category"]
        ),
        "original_category_correct": (
            original["category_correct"]
        ),
        "original_complete": original["complete"],
        "source_characters": len(
            original["passages"][0]["text"]
        ),
        "retained_characters": len(
            case["passages"][0]["text"]
        ),
    }

    if case["condition"] == "O2":

        correct = (
            complete
            and predicted == case["expected_category"]
        )

        record["category_correct"] = correct

        record["property_correct"] = {
            name: (
                properties[name]
                == case["expected_properties"][name]
            )
            for name in PROPERTIES
        }

        record["exact_properties"] = all(
            record["property_correct"].values()
        )

        record["transition"] = {
            (False, False): "both_incorrect",
            (False, True): "corrected",
            (True, False): "regressed",
            (True, True): "both_correct",
        }[
            bool(original["category_correct"]),
            bool(correct),
        ]

        label = (
            "PASS" if correct else "FAIL"
        )

    else:

        # Descriptive negative-control measurements.
        # No universal negative reference is imposed.

        record["determinate_category"] = (
            complete
            and predicted != "unresolved"
        )

        record["positive_properties"] = [
            name for name, value in properties.items()
            if value == "present"
        ]

        record["matches_competing_category"] = (
            complete
            and predicted == original_records[
                original["pair_id"] + "-"
                + str(
                    3 - int(
                        original["case_id"].rsplit(
                            "-", 1
                        )[1]
                    )
                )
            ]["expected_category"]
        )

        label = "NEGATIVE CONTROL"

    write_json(
        ROOT / "completed" / f"{case['case_id']}.json",
        record,
    )

    results.append(record)

    print(
        f"{len(results):>3}/{len(selected)} "
        f"{case['case_id']:<40} "
        f"{str(predicted):<24} "
        f"{label}",
        flush=True,
    )


# O1 versus O2: paired recovery and regression.

localized = [
    r for r in results
    if r["condition"] == "O2"
]

groups = defaultdict(list)

for record in localized:

    groups["all"].append(record)
    groups[record["family"]].append(record)
    groups[
        "category:" + record["expected_category"]
    ].append(record)

localization_summary = {}

print("\nLOCALIZATION RECOVERY: O1 -> O2")

for group, records in sorted(groups.items()):

    transitions = Counter(
        r["transition"] for r in records
    )

    old = sum(
        r["original_category_correct"]
        for r in records
    )

    new = sum(
        r["category_correct"]
        for r in records
    )

    exact = sum(
        r["exact_properties"]
        for r in records
    )

    old_errors = len(records) - old

    summary = {
        "cases": len(records),
        "original_correct": old,
        "localized_correct": new,
        "localized_exact_properties": exact,
        "transitions": dict(transitions),
        "recovery_rate": (
            transitions["corrected"] / old_errors
            if old_errors else None
        ),
        "regression_rate": (
            transitions["regressed"] / old
            if old else None
        ),
        "original_characters": sum(
            r["source_characters"]
            for r in records
        ),
        "localized_characters": sum(
            r["retained_characters"]
            for r in records
        ),
    }

    localization_summary[group] = summary

    print(
        f"{group:<34} "
        f"{old}/{len(records)} -> "
        f"{new}/{len(records)} "
        f"corrected={transitions['corrected']} "
        f"regressed={transitions['regressed']} "
        f"exact={exact}/{len(records)}"
    )


# Compare individual properties under O1 and O2.

property_summary = {}

print("\nELEMENTARY PROPERTY RECOVERY")

for name in PROPERTIES:

    transitions = Counter()

    for record in localized:

        expected = record["expected_properties"][name]

        before = record["original_properties"][name]
        after = record["properties"][name]

        transitions[
            (before == expected, after == expected)
        ] += 1

    old = (
        transitions[(True, True)]
        + transitions[(True, False)]
    )

    new = (
        transitions[(True, True)]
        + transitions[(False, True)]
    )

    property_summary[name] = {
        "cases": len(localized),
        "original_correct": old,
        "localized_correct": new,
        "corrected": transitions[(False, True)],
        "regressed": transitions[(True, False)],
    }

    print(
        f"{name:<32} "
        f"{old}/{len(localized)} -> "
        f"{new}/{len(localized)} "
        f"corrected={transitions[(False, True)]} "
        f"regressed={transitions[(True, False)]}"
    )


# O3: behaviour under competing evidence.

negative = [
    r for r in results
    if r["condition"] == "O3"
]

negative_groups = defaultdict(list)

for record in negative:
    negative_groups["all"].append(record)
    negative_groups[record["family"]].append(record)

negative_summary = {}

print("\nCOMPETING EVIDENCE: O3")

for group, records in sorted(negative_groups.items()):

    summary = {
        "cases": len(records),
        "complete": sum(
            r["complete"] for r in records
        ),
        "unresolved": sum(
            r["predicted_category"] == "unresolved"
            for r in records
        ),
        "determinate": sum(
            r["determinate_category"]
            for r in records
        ),
        "matches_competing_category": sum(
            r["matches_competing_category"]
            for r in records
        ),
        "any_positive_property": sum(
            bool(r["positive_properties"])
            for r in records
        ),
        "positive_property_counts": {
            name: sum(
                r["properties"][name] == "present"
                for r in records
            )
            for name in PROPERTIES
        },
        "category_distribution": dict(Counter(
            str(r["predicted_category"])
            for r in records
        )),
    }

    negative_summary[group] = summary

    print(
        f"{group:<30} "
        f"unresolved={summary['unresolved']}/{len(records)} "
        f"determinate={summary['determinate']}/{len(records)} "
        f"competing={summary['matches_competing_category']}"
    )


responses = [
    response
    for record in results
    for response in record["property_results"].values()
]

cost = {
    "property_evaluations": len(responses),
    "cache_hits": cache_hits,
    "new_requests": new_requests,
    "recorded_inference_seconds": sum(
        r.get("elapsed_seconds") or 0
        for r in responses
    ),
    "prompt_tokens": sum(
        r.get("prompt_eval_count") or 0
        for r in responses
    ),
    "generated_tokens": sum(
        r.get("eval_count") or 0
        for r in responses
    ),
    "statuses": dict(Counter(
        r["status"] for r in responses
    )),
    "invocation_seconds": time.monotonic() - start,
}

destination = ROOT / (
    "full"
    if args.limit is None
    else f"pilot-{args.limit}"
)

for filename, value in (
    ("results.json", results),
    ("localization-summary.json", localization_summary),
    ("property-summary.json", property_summary),
    ("negative-control-summary.json", negative_summary),
    ("cost.json", cost),
):
    write_json(destination / filename, value)

print("\nCOST")
print(json.dumps(cost, indent=2))
print("\nOutput:", destination)
