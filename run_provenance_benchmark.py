"""Evaluate proposition-conditioned epistemic provenance."""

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

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

BENCHMARK = Path(
    "benchmarks/proposition-conditioned-provenance-v1.json"
)

benchmark = json.loads(BENCHMARK.read_text())
cases = benchmark["cases"]

assert len(cases) == 120
assert len({c["case_id"] for c in cases}) == 120

if args.limit is not None:
    assert 0 < args.limit <= len(cases)

# Validate the reference annotations and projection
# before performing any model inference.

pairs = defaultdict(list)

for case in cases:

    assert set(case["expected_properties"]) == set(PROPERTIES)

    assert all(
        v in {"present", "absent", "unspecified"}
        for v in case["expected_properties"].values()
    )

    assert derive_category(
        case["expected_properties"]
    ) == case["expected_category"]

    pairs[case["pair_id"]].append(case)

assert len(pairs) == 60

for pair in pairs.values():
    assert len(pair) == 2
    assert pair[0]["passages"] == pair[1]["passages"]
    assert (
        pair[0]["claim"]["proposition"]
        != pair[1]["claim"]["proposition"]
    )

engine = FactorizedReconstructor(
    model=args.model
)

identity = {
    "version": "provenance-benchmark-v1",
    "engine": engine.identity,
    "benchmark_sha256": hashlib.sha256(
        BENCHMARK.read_bytes()
    ).hexdigest(),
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
    / "provenance-benchmark-v1"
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

    property_results = {}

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

        property_results[name] = response

    properties = {
        name: (
            response.get("value")
            if response["status"] == "ok"
            else None
        )
        for name, response in property_results.items()
    }

    property_correct = {
        name: (
            properties[name]
            == case["expected_properties"][name]
        )
        for name in PROPERTIES
    }

    complete = all(
        response["status"] == "ok"
        for response in property_results.values()
    )

    predicted = (
        derive_category(properties)
        if complete
        else None
    )

    category_correct = (
        complete
        and predicted == case["expected_category"]
    )

    exact_properties = all(
        property_correct.values()
    )

    record = {
        **case,
        "run_identity": run_identity,
        "property_results": property_results,
        "properties": properties,
        "property_correct": property_correct,
        "complete": complete,
        "predicted_category": predicted,
        "category_correct": category_correct,
        "exact_properties": exact_properties,
        "latent_property_error": (
            category_correct
            and not exact_properties
        ),
    }

    write_json(
        ROOT / "completed" / f"{case['case_id']}.json",
        record,
    )

    results.append(record)

    correct_count = sum(property_correct.values())

    print(
        f"{len(results):>3}/{len(selected)} "
        f"{case['case_id']:<36} "
        f"{str(predicted):<24} "
        f"properties={correct_count}/4 "
        f"{'PASS' if category_correct else 'FAIL'}",
        flush=True,
    )


def summarize(records):

    n = len(records)

    category_correct = sum(
        r["category_correct"] for r in records
    )

    exact_properties = sum(
        r["exact_properties"] for r in records
    )

    latent_errors = sum(
        r["latent_property_error"] for r in records
    )

    property_correct = sum(
        sum(r["property_correct"].values())
        for r in records
    )

    return {
        "cases": n,
        "complete": sum(r["complete"] for r in records),
        "category_correct": category_correct,
        "category_accuracy": category_correct / n,
        "property_correct": property_correct,
        "property_total": n * len(PROPERTIES),
        "property_accuracy": (
            property_correct / (n * len(PROPERTIES))
        ),
        "exact_property_vectors": exact_properties,
        "exact_property_vector_accuracy": (
            exact_properties / n
        ),
        "latent_property_errors": latent_errors,
        "latent_property_error_rate": (
            latent_errors / category_correct
            if category_correct else None
        ),
    }


groups = defaultdict(list)

for record in results:

    groups["all"].append(record)

    groups[
        "family:" + record["family"]
    ].append(record)

    groups[
        "category:" + record["expected_category"]
    ].append(record)

summary = {
    group: summarize(records)
    for group, records in sorted(groups.items())
}

print("\nPROVENANCE BENCHMARK SUMMARY")

for group, s in summary.items():

    print(
        f"{group:<38} "
        f"category={s['category_correct']:>3}/{s['cases']:<3} "
        f"properties={s['property_correct']:>3}/{s['property_total']:<3} "
        f"exact={s['exact_property_vectors']:>3}/{s['cases']:<3} "
        f"latent={s['latent_property_errors']}"
    )

# Property-specific confusion matrices.

property_summary = {}

for name in PROPERTIES:

    confusion = defaultdict(Counter)

    for record in results:

        expected = record["expected_properties"][name]
        predicted = record["properties"][name]

        confusion[expected][str(predicted)] += 1

    correct = sum(
        r["property_correct"][name]
        for r in results
    )

    property_summary[name] = {
        "correct": correct,
        "total": len(results),
        "accuracy": correct / len(results),
        "confusion": {
            expected: dict(counts)
            for expected, counts in confusion.items()
        },
    }

print("\nELEMENTARY PROPERTY ACCURACY")

for name, s in property_summary.items():

    print(
        f"{name:<32} "
        f"{s['correct']}/{s['total']} "
        f"({s['accuracy']:.2%})"
    )

# Evaluate both propositions sharing each passage.

observed_pairs = defaultdict(list)

for record in results:
    observed_pairs[record["pair_id"]].append(record)

pair_results = []

for pair_id, records in sorted(observed_pairs.items()):

    if len(records) != 2:
        continue

    pair_results.append({
        "pair_id": pair_id,
        "family": records[0]["family"],
        "case_ids": [r["case_id"] for r in records],
        "both_categories_correct": all(
            r["category_correct"] for r in records
        ),
        "both_property_vectors_correct": all(
            r["exact_properties"] for r in records
        ),
        "expected_categories": [
            r["expected_category"] for r in records
        ],
        "predicted_categories": [
            r["predicted_category"] for r in records
        ],
        "categorical_collapse": (
            all(r["complete"] for r in records)
            and records[0]["predicted_category"]
                == records[1]["predicted_category"]
            and records[0]["expected_category"]
                != records[1]["expected_category"]
        ),
    })

pair_groups = defaultdict(list)

for record in pair_results:
    pair_groups["all"].append(record)
    pair_groups[record["family"]].append(record)

pair_summary = {}

print("\nPAIRED DISCRIMINATION")

for group, records in sorted(pair_groups.items()):

    n = len(records)

    correct = sum(
        r["both_categories_correct"]
        for r in records
    )

    exact = sum(
        r["both_property_vectors_correct"]
        for r in records
    )

    collapse = sum(
        r["categorical_collapse"]
        for r in records
    )

    pair_summary[group] = {
        "pairs": n,
        "both_categories_correct": correct,
        "paired_category_accuracy": correct / n,
        "both_property_vectors_correct": exact,
        "paired_property_accuracy": exact / n,
        "categorical_collapse": collapse,
    }

    print(
        f"{group:<32} "
        f"category={correct}/{n} "
        f"exact={exact}/{n} "
        f"collapse={collapse}"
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
    ("summary.json", summary),
    ("property-summary.json", property_summary),
    ("pair-results.json", pair_results),
    ("pair-summary.json", pair_summary),
    ("cost.json", cost),
):

    write_json(destination / filename, value)

print("\nCOST")
print(json.dumps(cost, indent=2))
print("\nOutput:", destination)
