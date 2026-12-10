#!/usr/bin/env python3

import json
import math
import csv
from itertools import combinations
from pathlib import Path

SOURCE = Path("metadata/programme-index.json")

programmes = json.loads(SOURCE.read_text())

N = len({
    json.loads(line)["id"]
    for line in Path(
        "metadata/abstracts-clean.jsonl"
    ).read_text().splitlines()
    if line.strip()
})

members = {
    p["programme"]: {
        r["id"] for r in p["records"]
    }
    for p in programmes
}

relationships = []

for a, b in combinations(members, 2):

    A = members[a]
    B = members[b]

    intersection = A & B
    union = A | B

    count = len(intersection)

    if not count:
        continue

    expected = len(A) * len(B) / N

    relationships.append({
        "concept_a": a,
        "concept_b": b,
        "count_a": len(A),
        "count_b": len(B),
        "cooccurrences": count,
        "expected": round(expected, 3),
        "jaccard": round(count / len(union), 4),
        "lift": round(count / expected, 4),
        "cosine": round(
            count / math.sqrt(len(A) * len(B)), 4
        ),
        "p_b_given_a": round(count / len(A), 4),
        "p_a_given_b": round(count / len(B), 4),
        "record_ids": sorted(intersection),
    })

relationships.sort(
    key=lambda r: r["cooccurrences"],
    reverse=True,
)

Path(
    "metadata/programme-relationships.json"
).write_text(
    json.dumps(
        relationships,
        indent=2,
        ensure_ascii=False,
    )
)

print("MOST FREQUENT CONCEPTUAL ASSOCIATIONS")
print("=" * 88)

for r in relationships[:50]:
    print(
        f'{r["cooccurrences"]:4d}  '
        f'{r["concept_a"]:25s} '
        f'{r["concept_b"]:25s} '
        f'lift={r["lift"]:6.2f}'
    )

print("\nSTRONGEST ASSOCIATIONS (AT LEAST 5 RECORDS)")
print("=" * 88)

strong = sorted(
    (
        r for r in relationships
        if r["cooccurrences"] >= 5
    ),
    key=lambda r: r["lift"],
    reverse=True,
)

for r in strong[:50]:
    print(
        f'{r["cooccurrences"]:4d}  '
        f'{r["concept_a"]:25s} '
        f'{r["concept_b"]:25s} '
        f'lift={r["lift"]:6.2f}'
    )

with open(
    "metadata/programme-cooccurrence.csv",
    "w",
    newline="",
) as f:

    writer = csv.writer(f)
    names = list(members)

    writer.writerow(["Concept"] + names)

    for a in names:
        writer.writerow(
            [a] + [
                len(members[a] & members[b])
                for b in names
            ]
        )

print("\nTotal relationships:", len(relationships))
