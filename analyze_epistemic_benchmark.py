"""Analyze contrastive epistemic benchmark results."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "contrastive-benchmark-v1"
)

populations = {}
manifests = {}

for path in sorted(ROOT.glob("*/results.json")):

    manifest = json.loads(
        (path.parent / "run-manifest.json").read_text()
    )

    model = manifest["engine"]["model"]
    size = model.split(":")[-1]
    name = manifest["architecture"] + "_" + size

    if name in populations:
        raise RuntimeError(
            f"Multiple completed runs for {name}"
        )

    records = json.loads(path.read_text())

    assert len(records) == 120

    populations[name] = {
        r["case_id"]: r for r in records
    }

    assert len(populations[name]) == 120

    manifests[name] = manifest

    print(
        "Discovered:",
        name,
        path.parent.name,
        len(records),
        "cases",
    )

if not populations:
    raise RuntimeError("No completed benchmark runs found")

expected = {
    "comparative_3b",
    "comparative_8b",
    "independent_3b",
    "independent_8b",
}

missing = expected - set(populations)

if missing:
    print("\nWARNING: Missing configurations:", sorted(missing))

assert len({
    m["benchmark_sha256"]
    for m in manifests.values()
}) == 1

reference = next(iter(populations.values()))

assert all(
    set(population) == set(reference)
    for population in populations.values()
)

COMMON_LABELS = {
    "stance": {
        "preserved",
        "reversed",
        "misattributed",
        "undetermined",
    },
    "warrant": {
        "preserved",
        "overstated",
        "understated",
        "misclassified",
        "undetermined",
    },
}

eligible = sorted(
    case_id
    for case_id, record in reference.items()
    if record["expected_comparison"]
    in COMMON_LABELS[record["dimension"]]
)

excluded = sorted(
    set(reference) - set(eligible)
)

print("\nPrimary common-space cases:", len(eligible))
print("Secondary-only cases:", len(excluded))

summary = {
    "primary_cases": len(eligible),
    "secondary_only_cases": excluded,
    "missing_configurations": sorted(missing),
    "configurations": {},
    "paired_comparisons": [],
}


def correct(configuration, case_id):

    return populations[configuration][case_id][
        "comparison_correct"
    ]


for configuration, population in sorted(
    populations.items()
):

    groups = defaultdict(list)

    for case_id in eligible:

        record = population[case_id]

        groups["all"].append(case_id)
        groups[record["dimension"]].append(case_id)
        groups[record["family"]].append(case_id)

    scores = {}

    for group, ids in groups.items():

        n_correct = sum(
            correct(configuration, case_id)
            for case_id in ids
        )

        scores[group] = {
            "cases": len(ids),
            "correct": n_correct,
            "accuracy": n_correct / len(ids),
        }

    pair_groups = defaultdict(list)

    for case_id in eligible:

        pair_groups[
            population[case_id]["pair_id"]
        ].append(case_id)

    complete_pairs = [
        ids for ids in pair_groups.values()
        if len(ids) == 2
    ]

    correct_pairs = sum(
        all(
            correct(configuration, case_id)
            for case_id in ids
        )
        for ids in complete_pairs
    )

    responses = [
        r["response"]
        for r in population.values()
    ]

    seconds = sum(
        r.get("elapsed_seconds") or 0
        for r in responses
    )

    result = {
        "scores": scores,
        "complete_primary_pairs": len(complete_pairs),
        "correct_primary_pairs": correct_pairs,
        "paired_accuracy": (
            correct_pairs / len(complete_pairs)
            if complete_pairs else None
        ),
        "statuses": dict(Counter(
            r["status"] for r in responses
        )),
        "recorded_inference_seconds": seconds,
        "prompt_tokens": sum(
            r.get("prompt_eval_count") or 0
            for r in responses
        ),
        "generated_tokens": sum(
            r.get("eval_count") or 0
            for r in responses
        ),
    }

    if configuration.startswith("independent"):

        result["category_accuracy_all_cases"] = (
            sum(
                r["category_correct"] is True
                for r in population.values()
            ) / len(population)
        )

    print("\n" + "=" * 65)
    print(configuration)
    print("=" * 65)

    for group, score in sorted(scores.items()):

        print(
            f"{group:<24} "
            f"{score['correct']:>3}/{score['cases']:<3} "
            f"{score['accuracy']:>8.2%}"
        )

    print(
        "\nComplete pairs:",
        f"{correct_pairs}/{len(complete_pairs)}"
    )

    print("Inference seconds:", round(seconds, 3))
    print("Prompt tokens:", result["prompt_tokens"])
    print("Generated tokens:", result["generated_tokens"])
    print("Statuses:", result["statuses"])

    if "category_accuracy_all_cases" in result:

        print(
            "Independent category accuracy:",
            f"{result['category_accuracy_all_cases']:.2%}"
        )

    # Examine illustration versus completed computation.

    diagnostics = {}

    print("\nILLUSTRATION DIAGNOSTIC")

    for category in (
        "illustration",
        "computational_result",
    ):

        subset = [
            r for r in population.values()
            if r["family"] == "illustration"
            and r["expected_category"] == category
        ]

        diagnostic = {
            "cases": len(subset),
            "correct": sum(
                r["comparison_correct"]
                for r in subset
            ),
            "predicted_categories": dict(Counter(
                str(r["predicted_category"])
                for r in subset
            )),
            "predicted_comparisons": dict(Counter(
                str(r["predicted_comparison"])
                for r in subset
            )),
        }

        diagnostics[category] = diagnostic

        print(category)
        print(json.dumps(diagnostic, indent=2))

    result["illustration_diagnostics"] = diagnostics

    summary["configurations"][configuration] = result


print("\n" + "=" * 65)
print("PAIRWISE COMPLEMENTARITY")
print("=" * 65)

for first, second in itertools.combinations(
    sorted(populations), 2
):

    counts = Counter(
        (
            correct(first, case_id),
            correct(second, case_id),
        )
        for case_id in eligible
    )

    oracle = (
        len(eligible) - counts[False, False]
    ) / len(eligible)

    comparison = {
        "first": first,
        "second": second,
        "both_correct": counts[True, True],
        "first_only": counts[True, False],
        "second_only": counts[False, True],
        "both_incorrect": counts[False, False],
        "oracle_accuracy": oracle,
    }

    summary["paired_comparisons"].append(comparison)

    print(f"\n{first} + {second}")

    for key, value in comparison.items():

        if key not in {"first", "second"}:
            print(f"  {key:<20} {value}")


summary["all_configuration_oracle"] = sum(
    any(
        correct(configuration, case_id)
        for configuration in populations
    )
    for case_id in eligible
) / len(eligible)

print(
    "\nAvailable-configuration oracle:",
    f"{summary['all_configuration_oracle']:.2%}"
)

OUTPUT = ROOT / "analysis-v1"
OUTPUT.mkdir(exist_ok=True)

(OUTPUT / "benchmark-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

(OUTPUT / "source-manifests.json").write_text(
    json.dumps(manifests, indent=2) + "\n"
)

case_results = []

for case_id in sorted(reference):

    case_results.append({
        "case_id": case_id,
        "pair_id": reference[case_id]["pair_id"],
        "family": reference[case_id]["family"],
        "dimension": reference[case_id]["dimension"],
        "primary_eligible": case_id in eligible,
        "expected_category": reference[case_id][
            "expected_category"
        ],
        "expected_comparison": reference[case_id][
            "expected_comparison"
        ],
        "outcomes": {
            name: {
                "correct": population[case_id][
                    "comparison_correct"
                ],
                "category": population[case_id][
                    "predicted_category"
                ],
                "comparison": population[case_id][
                    "predicted_comparison"
                ],
            }
            for name, population in populations.items()
        },
    })

(OUTPUT / "case-level-results.json").write_text(
    json.dumps(case_results, indent=2) + "\n"
)

print("\nOutput:", OUTPUT)
