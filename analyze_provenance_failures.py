"""Localize proposition-conditioned reconstruction errors."""

import json
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "provenance-benchmark-v1"
)

OUTPUT = BASE / "failure-analysis-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

reports = []
errors = []

for path in sorted(BASE.glob("*/full/results.json")):

    manifest = json.loads(
        (path.parent.parent / "run-manifest.json")
        .read_text()
    )

    model = manifest["engine"]["model"]
    records = json.loads(path.read_text())

    assert len(records) == 120

    print("\nMODEL:", model)
    print("RUN:", path.parent.parent.name)

    transitions = Counter()
    family_transitions = Counter()
    category_transitions = Counter()
    latent_transitions = Counter()
    by_family = defaultdict(list)
    paired = defaultdict(list)

    for record in records:

        family = record["family"]
        expected_category = record["expected_category"]
        predicted_category = record["predicted_category"]

        by_family[family].append(record)
        paired[record["pair_id"]].append(record)

        category_transitions[
            (family, expected_category, predicted_category)
        ] += 1

        for name, expected in (
            record["expected_properties"].items()
        ):

            predicted = record["properties"][name]

            if expected == predicted:
                continue

            transitions[
                (name, expected, predicted)
            ] += 1

            family_transitions[
                (family, name, expected, predicted)
            ] += 1

            if record["category_correct"]:

                latent_transitions[
                    (name, expected, predicted)
                ] += 1

            errors.append({
                "model": model,
                "run": path.parent.parent.name,
                "case_id": record["case_id"],
                "family": family,
                "property": name,
                "expected": expected,
                "predicted": predicted,
                "category_correct": (
                    record["category_correct"]
                ),
                "expected_category": expected_category,
                "predicted_category": predicted_category,
                "proposition": (
                    record["claim"]["proposition"]
                ),
                "passages": record["passages"],
            })

    print("\nELEMENTARY ERROR TRANSITIONS")

    for (name, expected, predicted), count in (
        transitions.most_common()
    ):

        print(
            f"{name:<30} "
            f"{expected:>12} -> "
            f"{str(predicted):<12} "
            f"{count:>3}"
        )

    print("\nFAMILY-SPECIFIC ERRORS")

    for key, count in sorted(
        family_transitions.items(),
        key=lambda item: (
            item[0][0],
            -item[1],
            str(item[0]),
        ),
    ):

        family, name, expected, predicted = key

        print(
            f"{family:<28} "
            f"{name:<28} "
            f"{expected:>12} -> "
            f"{str(predicted):<12} "
            f"{count:>3}"
        )

    print("\nINCORRECT CATEGORY TRANSITIONS")

    for key, count in category_transitions.most_common():

        family, expected, predicted = key

        if expected == predicted:
            continue

        print(
            f"{family:<28} "
            f"{expected:>24} -> "
            f"{str(predicted):<24} "
            f"{count:>3}"
        )

    print("\nLATENT PROPERTY ERRORS")

    for key, count in latent_transitions.most_common():

        name, expected, predicted = key

        print(
            f"{name:<30} "
            f"{expected:>12} -> "
            f"{str(predicted):<12} "
            f"{count:>3}"
        )

    # A candidate binding error occurs when the
    # incorrect property value assigned to one target
    # matches the reference value for the other target.

    binding_candidates = Counter()
    binding_details = []

    for pair_id, pair in paired.items():

        assert len(pair) == 2

        for target, other in (
            (pair[0], pair[1]),
            (pair[1], pair[0]),
        ):

            for name, expected in (
                target["expected_properties"].items()
            ):

                other_expected = (
                    other["expected_properties"][name]
                )

                predicted = target["properties"][name]

                if (
                    expected != other_expected
                    and predicted == other_expected
                ):

                    binding_candidates[
                        (target["family"], name)
                    ] += 1

                    binding_details.append({
                        "pair_id": pair_id,
                        "case_id": target["case_id"],
                        "other_case_id": other["case_id"],
                        "property": name,
                        "expected": expected,
                        "predicted": predicted,
                        "other_expected": other_expected,
                    })

    print("\nCANDIDATE CROSS-PROPOSITION TRANSFERS")

    for (family, name), count in (
        binding_candidates.most_common()
    ):

        print(
            f"{family:<30} "
            f"{name:<30} "
            f"{count}"
        )

    print(
        "Total candidate transfers:",
        len(binding_details),
    )

    print(
        "Total elementary errors:",
        sum(transitions.values()),
    )

    def serialize(counter):

        return [
            {
                "transition": list(key),
                "count": count,
            }
            for key, count in counter.most_common()
        ]

    reports.append({
        "model": model,
        "run": path.parent.parent.name,
        "elementary_errors": sum(transitions.values()),
        "property_transitions": serialize(transitions),
        "family_transitions": serialize(
            family_transitions
        ),
        "category_transitions": serialize(
            category_transitions
        ),
        "latent_transitions": serialize(
            latent_transitions
        ),
        "candidate_binding_errors": binding_details,
        "candidate_binding_counts": serialize(
            binding_candidates
        ),
    })

for filename, value in (
    ("failure-summary.json", reports),
    ("elementary-errors.json", errors),
):

    (OUTPUT / filename).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", OUTPUT)
