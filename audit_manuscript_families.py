#!/usr/bin/env python3

import csv
import json

from collections import Counter, defaultdict
from pathlib import Path


ROOT = (
    Path(__file__).resolve().parent
    / "experiments"
    / "representational-sufficiency"
    / "inventory-v2"
)

families = defaultdict(list)

with (ROOT / "eligible-documents.jsonl").open(
    encoding="utf-8"
) as stream:
    for line in stream:
        record = json.loads(line)

        families[
            record["provisional_family_id"]
        ].append(record)


catalogue = []

for family_id, versions in families.items():

    versions.sort(
        key=lambda record: (
            record["date"],
            record["id"],
        )
    )

    authors = sorted({
        record["author"]
        for record in versions
        if record["author"]
    })

    titles = sorted({
        record["title"]
        for record in versions
    })

    dates = sorted({
        record["date"]
        for record in versions
        if record["date"]
    })

    explicit_flyxion = any(
        "flyxion" in author.casefold()
        for author in authors
    )

    word_counts = [
        sum(record["word_counts"].values())
        for record in versions
    ]

    catalogue.append({
        "provisional_family_id": family_id,
        "title": titles[0],
        "title_variants": titles,
        "version_count": len(versions),
        "authors": authors,
        "dates": dates,
        "explicit_flyxion_attribution":
            explicit_flyxion,
        "minimum_words": min(word_counts),
        "maximum_words": max(word_counts),
        "family_verified": False,
        "selected_document_id": None,
        "versions": [
            {
                "document_id": record["id"],
                "title": record["title"],
                "author": record["author"],
                "date": record["date"],
                "paths": record["paths"],
                "word_counts": record["word_counts"],
            }
            for record in versions
        ],
    })


catalogue.sort(
    key=lambda family: (
        -family["version_count"],
        family["title"].casefold(),
    )
)

(ROOT / "manuscript-families.json").write_text(
    json.dumps(
        catalogue,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

with (ROOT / "manuscript-families.tsv").open(
    "w",
    encoding="utf-8",
    newline="",
) as stream:

    writer = csv.writer(stream, delimiter="\t")

    writer.writerow([
        "family_id",
        "versions",
        "explicit_flyxion",
        "minimum_words",
        "maximum_words",
        "authors",
        "dates",
        "title",
    ])

    for family in catalogue:
        writer.writerow([
            family["provisional_family_id"],
            family["version_count"],
            family["explicit_flyxion_attribution"],
            family["minimum_words"],
            family["maximum_words"],
            "; ".join(family["authors"]),
            "; ".join(family["dates"]),
            family["title"],
        ])


distribution = Counter(
    family["version_count"]
    for family in catalogue
)

summary = {
    "provisional_families": len(catalogue),

    "eligible_document_records": sum(
        family["version_count"]
        for family in catalogue
    ),

    "single_version_families": distribution[1],

    "multiple_version_families": sum(
        family["version_count"] > 1
        for family in catalogue
    ),

    "largest_family": max(
        distribution,
        default=0,
    ),

    "explicit_flyxion_families": sum(
        family["explicit_flyxion_attribution"]
        for family in catalogue
    ),

    "families_without_author_metadata": sum(
        not family["authors"]
        for family in catalogue
    ),

    "families_with_multiple_author_strings": sum(
        len(family["authors"]) > 1
        for family in catalogue
    ),

    "version_count_distribution": dict(
        sorted(distribution.items())
    ),

    "family_identification_verified": False,
    "confirmatory_sample_selected": False,
}

(ROOT / "family-audit.json").write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8",
)

print(json.dumps(summary, indent=2))

print("\nLargest provisional families:\n")

for family in catalogue[:25]:
    print(
        f'{family["version_count"]:3d}  '
        f'{family["title"]}'
    )
