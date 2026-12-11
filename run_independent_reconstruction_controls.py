"""Test independent stance and warrant reconstruction."""

import argparse
import json
from pathlib import Path
from collections import Counter

from corpus_engine.epistemic.reconstruction import (
    IndependentReconstructor,
    fingerprint,
)

SOURCE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "warrant-controls-v1/323a57b85ef58ae3/"
    "results.json"
)

EXPECTED = {
    "stance_affirmative": "endorses",
    "stance_negative_proposition": "endorses",
    "stance_refutation_preserved": "refutes",
    "stance_actual_reversal": "refutes",
    "stance_external_attribution": "examines",
    "stance_examination": "examines",
    "stance_unavailable": "indeterminate",

    "warrant_definition": "definition",
    "warrant_conjecture": "conjecture",
    "warrant_hypothesis": "hypothesis",
    "warrant_overstatement": "conjecture",
    "warrant_understatement": "formal_result",
    "warrant_external_report": "reported_external_claim",
    "warrant_illustration": "illustration",
    "warrant_methodological_proposal": "methodological_proposal",
    "warrant_wrong_evidence_type": "computational_result",
    "warrant_unavailable": "indeterminate",
}

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="granite4.1:3b",
)

args = parser.parse_args()

records = json.loads(SOURCE.read_text())

records = [
    r for r in records
    if r["dimension"] in {"stance", "warrant"}
]

assert len(records) == 17

assert {
    r["case"] for r in records
} == set(EXPECTED)

model = IndependentReconstructor(
    model=args.model,
)

identity = {
    "version": "independent-reconstruction-controls-v1",
    "model": model.identity,
    "source_sha256": fingerprint(records),
    "expected": EXPECTED,
}

run_identity = fingerprint(identity)

OUTPUT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "independent-reconstruction-controls-v1"
) / run_identity[:16]

OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

for record in records:

    dimension = record["dimension"]

    result = model.reconstruct(
        record["claim"],
        record["passages"],
        dimension,
    )

    predicted = result.get("classification")
    expected = EXPECTED[record["case"]]

    correct = predicted == expected

    original_label = record["claim"][
        "stance"
        if dimension == "stance"
        else "epistemic_status"
    ]

    results.append({
        "case": record["case"],
        "dimension": dimension,
        "claim": record["claim"],
        "passages": record["passages"],
        "original_label": original_label,
        "expected": expected,
        "predicted": predicted,
        "correct": correct,
        "previous_judgement": record["predicted"],
        "previous_correct": record["correct"],
        **result,
    })

    print(
        f"{record['case']:<34} "
        f"{expected:<26} "
        f"{str(predicted):<26} "
        f"{'PASS' if correct else 'FAIL'}",
        flush=True,
    )

summary = {}

print("\nCONTROL SUMMARY")

for dimension in ("stance", "warrant"):

    subset = [
        r for r in results
        if r["dimension"] == dimension
    ]

    correct = sum(r["correct"] for r in subset)

    previous_correct = sum(
        r["previous_correct"] for r in subset
    )

    summary[dimension] = {
        "cases": len(subset),
        "correct": correct,
        "accuracy": correct / len(subset),
        "previous_correct": previous_correct,
        "previous_accuracy": (
            previous_correct / len(subset)
        ),
        "predictions": dict(Counter(
            str(r["predicted"])
            for r in subset
        )),
        "failed_cases": [
            r["case"] for r in subset
            if not r["correct"]
        ],
    }

    print(
        dimension,
        f"{previous_correct}/{len(subset)} -> "
        f"{correct}/{len(subset)}",
    )

for filename, data in (
    ("run-manifest.json", identity),
    ("results.json", results),
    ("summary.json", summary),
):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", OUTPUT)
