"""Retrospective information-order audit."""

import json
from pathlib import Path
from collections import defaultdict

from corpus_engine.epistemic.information_order import (
    compare_vectors,
    aggregate_comparisons,
)

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

groups = defaultdict(list)

directories = (
    "provenance-benchmark-v1",
    "localization-controls-v1",
    "lexical-reconstruction-v1",
)

for directory in directories:

    for path in sorted(
        (BASE / directory).glob("*/full/results.json")
    ):

        manifest = json.loads(
            (path.parent.parent / "run-manifest.json")
            .read_text()
        )

        model = manifest["engine"]["model"]
        run_id = path.parent.parent.name

        for record in json.loads(path.read_text()):

            reference = record.get("expected_properties")

            if reference is None:
                continue

            observed = record["properties"]

            comparison = compare_vectors(
                reference,
                observed,
            )

            condition = record.get(
                "condition",
                record.get("method", "O1"),
            )

            key = (
                directory,
                model,
                run_id,
                condition,
            )

            groups[key].append(comparison)

output = []

print("EPISTEMIC INFORMATION-ORDER AUDIT")

for key, comparisons in sorted(groups.items()):

    directory, model, run_id, condition = key

    result = aggregate_comparisons(comparisons)

    output.append({
        "experiment": directory,
        "model": model,
        "run_id": run_id,
        "condition": condition,
        **result,
    })

    print(
        f"\n{directory} | {model} | {condition}"
    )

    print(
        f"Exact vectors: "
        f"{result['exact_vectors']}/{result['vectors']}"
    )

    print(
        f"Conservative vectors: "
        f"{result['conservative_vectors']}/"
        f"{result['vectors']}"
    )

    for label, fraction in result["fractions"].items():

        print(
            f"{label:<25} "
            f"{result['counts'][label]:>4} "
            f"({fraction:.2%})"
        )

destination = (
    BASE
    / "information-order-audit-v1.json"
)

destination.write_text(
    json.dumps(output, indent=2) + "\n"
)

print("\nOutput:", destination)
