"""Evaluate factorized epistemic reconstruction."""

import argparse
import json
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

terminology = json.loads(
    (
        BASE
        / "terminology-controls-v1"
        / "a45cf330287972c5"
        / "cases.json"
    ).read_text()
)

benchmark = json.loads(
    Path(
        "benchmarks/epistemic-contrastive-v1.json"
    ).read_text()
)["cases"]

cases = [
    {
        **case,
        "control_family": "terminology",
    }
    for case in terminology
]

cases.extend(
    {
        **case,
        "control_family": "illustration",
        "description_id": "illustration",
    }
    for case in benchmark
    if case["family"] == "illustration"
)

assert len(cases) == 95
assert len({c["case_id"] for c in cases}) == 95

engine = FactorizedReconstructor(
    model=args.model
)

identity = {
    "version": "factorized-controls-v1",
    "engine": engine.identity,
    "cases_sha256": fingerprint(cases),
}

run_identity = fingerprint(identity)

ROOT = (
    BASE
    / "factorized-controls-v1"
    / run_identity[:16]
)

ROOT.mkdir(parents=True, exist_ok=True)


def write_json(path, value):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

    temporary.replace(path)


write_json(ROOT / "run-manifest.json", identity)
write_json(ROOT / "cases.json", cases)

selected = (
    cases[:args.limit]
    if args.limit is not None
    else cases
)

results = []
start = time.monotonic()

for case in selected:

    property_results = {}

    for property_name in PROPERTIES:

        checkpoint = (
            ROOT
            / "properties"
            / case["case_id"]
            / f"{property_name}.json"
        )

        if checkpoint.exists():

            saved = json.loads(
                checkpoint.read_text()
            )

            assert saved["run_identity"] == run_identity
            assert saved["case_id"] == case["case_id"]
            assert saved["property_name"] == property_name

            response = saved["response"]

        else:

            response = engine.classify_property(
                case["claim"],
                case["passages"],
                property_name,
            )

            write_json(checkpoint, {
                "run_identity": run_identity,
                "case_id": case["case_id"],
                "property_name": property_name,
                "response": response,
            })

        property_results[property_name] = response

    properties = {
        name: response.get("value")
        for name, response in property_results.items()
    }

    predicted = derive_category(properties)

    record = {
        **case,
        "run_identity": run_identity,
        "property_results": property_results,
        "properties": properties,
        "predicted_category": predicted,
        "correct": (
            predicted == case["expected_category"]
        ),
    }

    write_json(
        ROOT / "completed" / f"{case['case_id']}.json",
        record,
    )

    results.append(record)

    print(
        f"{len(results):>3}/{len(selected)} "
        f"{case['case_id']:<38} "
        f"{predicted:<24} "
        f"{'PASS' if record['correct'] else 'FAIL'}",
        flush=True,
    )

groups = defaultdict(list)

for record in results:

    groups["all"].append(record)

    groups[record["control_family"]].append(record)

    groups[
        "category:" + record["expected_category"]
    ].append(record)

    groups[
        "description:" + record["description_id"]
    ].append(record)

summary = {}

print("\nFACTORIZED CONTROL SUMMARY")

for group, subset in sorted(groups.items()):

    correct = sum(r["correct"] for r in subset)

    summary[group] = {
        "cases": len(subset),
        "correct": correct,
        "accuracy": correct / len(subset),
        "predictions": dict(Counter(
            r["predicted_category"]
            for r in subset
        )),
        "property_distributions": {
            name: dict(Counter(
                str(r["properties"][name])
                for r in subset
            ))
            for name in PROPERTIES
        },
    }

    print(
        f"{group:<50} "
        f"{correct}/{len(subset)}"
    )

responses = [
    response
    for record in results
    for response in record["property_results"].values()
]

cost = {
    "property_evaluations": len(responses),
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

write_json(destination / "results.json", results)
write_json(destination / "summary.json", summary)
write_json(destination / "cost.json", cost)

print("\nCOST")
print(json.dumps(cost, indent=2))
print("\nOutput:", destination)
