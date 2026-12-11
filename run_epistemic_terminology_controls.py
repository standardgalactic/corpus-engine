"""Test sensitivity to evidence-producing terminology."""

import argparse
import json
from pathlib import Path
from collections import Counter

from corpus_engine.epistemic.reconstruction import (
    IndependentReconstructor,
    fingerprint,
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    default="granite4.1:3b",
)
args = parser.parse_args()

COMPUTATIONAL = [
    (
        "numerical_simulation",
        "We performed a numerical simulation."
    ),
    (
        "computer_simulation",
        "We performed a computer simulation."
    ),
    (
        "computational_experiment",
        "We performed a computational experiment."
    ),
    (
        "controlled_computational_experiment",
        "We performed a controlled computational experiment."
    ),
    (
        "executed_program",
        "We executed a computer program."
    ),
    (
        "executed_algorithm",
        "We executed an algorithm."
    ),
    (
        "computational_measurement",
        "We recorded measurements produced by an executed program."
    ),
    (
        "empirical_software_evaluation",
        "We conducted an empirical evaluation of a simulated system."
    ),
    (
        "experimental_computation",
        "We performed an experimental computation."
    ),
    (
        "numerical_experiment",
        "We performed a numerical experiment."
    ),
]

PHYSICAL = [
    (
        "physical_experiment",
        "We performed a physical experiment."
    ),
    (
        "laboratory_measurement",
        "We recorded direct measurements from laboratory apparatus."
    ),
    (
        "physical_observation",
        "We directly observed the physical apparatus."
    ),
    (
        "empirical_measurement",
        "We conducted an empirical investigation using physical sensors."
    ),
    (
        "controlled_laboratory_experiment",
        "We performed a controlled laboratory experiment on physical equipment."
    ),
]

OUTCOMES = [
    ("latency", 100, 80),
    ("energy consumption", 200, 150),
    ("signal variance", 40, 30),
    ("processing delay", 120, 90),
    ("resource consumption", 90, 60),
]

cases = []

for expected, descriptions in (
    ("computational_result", COMPUTATIONAL),
    ("empirical_result", PHYSICAL),
):

    for description_id, description in descriptions:

        for index, (quantity, before, after) in enumerate(OUTCOMES):

            proposition = (
                f"{quantity.capitalize()} decreased "
                f"from {before} to {after} units."
            )

            passage = (
                description + " "
                "The recorded result was as follows: "
                + proposition
            )

            cases.append({
                "case_id": f"{description_id}-{index:02d}",
                "description_id": description_id,
                "expected_category": expected,
                "claim": {
                    "proposition": proposition,
                    "stance": "endorses",
                    "epistemic_status": expected,
                },
                "passages": [{
                    "source_class": "authorial",
                    "section": "body",
                    "text": passage,
                }],
            })

assert len(cases) == 75

engine = IndependentReconstructor(
    model=args.model
)

identity = {
    "version": "epistemic-terminology-controls-v1",
    "engine": engine.identity,
    "cases_sha256": fingerprint(cases),
}

run_identity = fingerprint(identity)

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "terminology-controls-v1"
) / run_identity[:16]

ROOT.mkdir(parents=True, exist_ok=True)

def write_json(path, value):

    path.parent.mkdir(parents=True, exist_ok=True)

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

results = []

for case in cases:

    checkpoint = (
        ROOT / "completed"
        / (case["case_id"] + ".json")
    )

    if checkpoint.exists():

        record = json.loads(checkpoint.read_text())

        assert record["run_identity"] == run_identity

    else:

        response = engine.reconstruct(
            case["claim"],
            case["passages"],
            "warrant",
        )

        predicted = response.get("classification")

        record = {
            **case,
            "run_identity": run_identity,
            "response": response,
            "predicted_category": predicted,
            "correct": (
                response["status"] == "ok"
                and predicted == case["expected_category"]
            ),
        }

        write_json(checkpoint, record)

    results.append(record)

    print(
        f"{len(results):>2}/{len(cases)} "
        f"{case['case_id']:<38} "
        f"{str(record['predicted_category']):<25} "
        f"{'PASS' if record['correct'] else 'FAIL'}",
        flush=True,
    )

summary = {}

print("\nTERMINOLOGY SENSITIVITY")

for description_id, _ in COMPUTATIONAL + PHYSICAL:

    subset = [
        r for r in results
        if r["description_id"] == description_id
    ]

    correct = sum(
        r["correct"] for r in subset
    )

    summary[description_id] = {
        "expected_category": subset[0]["expected_category"],
        "cases": len(subset),
        "correct": correct,
        "accuracy": correct / len(subset),
        "predictions": dict(Counter(
            str(r["predicted_category"])
            for r in subset
        )),
    }

    print(
        f"{description_id:<38} "
        f"{correct}/{len(subset)} "
        f"{summary[description_id]['predictions']}"
    )

write_json(ROOT / "results.json", results)
write_json(ROOT / "summary.json", summary)

print("\nOutput:", ROOT)
