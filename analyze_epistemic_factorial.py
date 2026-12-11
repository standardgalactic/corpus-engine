"""Analyze the two-by-two epistemic classification experiment."""

import json
from pathlib import Path
from collections import Counter

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

RUNS = {
    "comparative_3b": (
        "warrant-controls-v1/323a57b85ef58ae3"
    ),
    "comparative_8b": (
        "warrant-controls-v1/e6890e46caa45a69"
    ),
    "independent_3b": (
        "independent-reconstruction-controls-v1/"
        "74a906176bf9b985"
    ),
    "independent_8b": (
        "independent-reconstruction-controls-v1/"
        "ccd58e7464bbf2b9"
    ),
}

OUTPUT = ROOT / "epistemic-factorial-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

populations = {}
manifests = {}

for name, relative_path in RUNS.items():

    path = ROOT / relative_path

    records = json.loads(
        (path / "results.json").read_text()
    )

    manifests[name] = json.loads(
        (path / "run-manifest.json").read_text()
    )

    selected = [
        r for r in records
        if r["dimension"] in {"stance", "warrant"}
    ]

    assert len(selected) == 17

    populations[name] = {
        r["case"]: r for r in selected
    }

    assert len(populations[name]) == 17

case_ids = sorted(
    populations["comparative_3b"]
)

assert all(
    set(population) == set(case_ids)
    for population in populations.values()
)

cases = []

for case_id in case_ids:

    reference = populations["comparative_3b"][case_id]

    for population in populations.values():
        record = population[case_id]

        assert record["claim"] == reference["claim"]
        assert record["passages"] == reference["passages"]
        assert record["dimension"] == reference["dimension"]

    cases.append({
        "case": case_id,
        "dimension": reference["dimension"],
        "claim": reference["claim"],
        "outcomes": {
            name: {
                "expected": population[case_id]["expected"],
                "predicted": population[case_id]["predicted"],
                "correct": population[case_id]["correct"],
            }
            for name, population in populations.items()
        },
    })


def accuracy(name, subset):
    return sum(
        r["outcomes"][name]["correct"]
        for r in subset
    ) / len(subset)


def compare(first, second, subset):

    counts = Counter()

    for case in subset:

        a = case["outcomes"][first]["correct"]
        b = case["outcomes"][second]["correct"]

        transition = {
            (False, False): "both_incorrect",
            (False, True): "corrected",
            (True, False): "regressed",
            (True, True): "both_correct",
        }[a, b]

        counts[transition] += 1

    return {
        "first": first,
        "second": second,
        "cases": len(subset),
        "accuracy_difference": (
            accuracy(second, subset)
            - accuracy(first, subset)
        ),
        "transitions": dict(counts),
    }


summary = {}

for dimension in ("all", "stance", "warrant"):

    subset = [
        r for r in cases
        if dimension == "all"
        or r["dimension"] == dimension
    ]

    scores = {
        name: accuracy(name, subset)
        for name in RUNS
    }

    c3 = scores["comparative_3b"]
    c8 = scores["comparative_8b"]
    i3 = scores["independent_3b"]
    i8 = scores["independent_8b"]

    summary[dimension] = {
        "cases": len(subset),
        "accuracy": scores,
        "decomposition_effect_3b": i3 - c3,
        "decomposition_effect_8b": i8 - c8,
        "scaling_effect_comparative": c8 - c3,
        "scaling_effect_independent": i8 - i3,
        "interaction": (i8 - c8) - (i3 - c3),
        "paired_comparisons": [
            compare(a, b, subset)
            for a, b in (
                ("comparative_3b", "independent_3b"),
                ("comparative_8b", "independent_8b"),
                ("comparative_3b", "comparative_8b"),
                ("independent_3b", "independent_8b"),
                ("comparative_8b", "independent_3b"),
            )
        ],
    }

print(json.dumps(summary, indent=2))

print("\nCASE-LEVEL CORRECTNESS")

print(
    f"{'Case':<36}"
    f"{'C3':>5}"
    f"{'C8':>5}"
    f"{'I3':>5}"
    f"{'I8':>5}"
)

for case in cases:

    print(
        f"{case['case']:<36}"
        + "".join(
            f"{int(case['outcomes'][name]['correct']):>5}"
            for name in RUNS
        )
    )

for filename, data in (
    ("factorial-summary.json", summary),
    ("case-level-results.json", cases),
    ("source-manifests.json", manifests),
    ("source-runs.json", RUNS),
):

    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", OUTPUT)
