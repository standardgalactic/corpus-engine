#!/usr/bin/env python3

import json
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path("categories/v1/granite4.1-3b")
OUTPUT = Path("metadata/category-analysis.txt")

records = [
    json.loads(p.read_text())
    for p in sorted(SOURCE.glob("*.json"))
]

fields = [
    "domains",
    "conceptual_families",
    "formal_frameworks",
    "methodologies",
    "distinctive_terminology",
    "document_type",
    "epistemic_status",
]

def normalize(value):
    return " ".join(value.casefold().split())

report = [
    "FLYXION RESEARCH CORPUS",
    "Inductive Category Analysis",
    "=" * 72,
    f"Classified records: {len(records)}",
    "",
]

statistics = {}

for field in fields:
    counts = Counter()

    for record in records:
        values = record.get(field, [])

        if isinstance(values, str):
            values = [values]

        # Count each category once per manuscript.
        counts.update({
            normalize(v)
            for v in values
            if v.strip()
        })

    statistics[field] = dict(counts.most_common())

    report.extend([
        "=" * 72,
        field.upper().replace("_", " "),
        f"Distinct categories: {len(counts)}",
        f"Total assignments: {sum(counts.values())}",
        "=" * 72,
    ])

    for term, count in counts.most_common(100):
        percentage = 100 * count / len(records)

        report.append(
            f"{count:5d}  {percentage:6.2f}%  {term}"
        )

    report.append("")

OUTPUT.write_text(
    "\n".join(report),
    encoding="utf-8",
)

Path("metadata/category-frequencies.json").write_text(
    json.dumps(
        statistics,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n".join(report))
