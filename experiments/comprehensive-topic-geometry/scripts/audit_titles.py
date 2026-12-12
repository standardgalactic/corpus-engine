#!/usr/bin/env python3

import json
import re
import csv
import unicodedata

from pathlib import Path
from collections import defaultdict

HOME = Path.home()

BASE = HOME / "corpus-engine/experiments/comprehensive-topic-geometry"

CHRON = HOME / "corpus-inventory/chronology/derived"

PATTERNS = {
    "latex_residue":
        r"\\|[{}]|\$",

    "latex_dimension":
        r"\b\d+(?:\.\d+)?(?:pt|em|ex|mm|cm)\b",

    "numeric_prefix":
        r"^\d{3,}\s",

    "numeric_letter_join":
        r"\d{3,}[A-Za-z]",

    "split_small_caps":
        r"\b[BCDFGHJKLMNPQRSTVWXYZ]\s+[A-Z]{2,}\b",

    "author_attribution":
        r"\b(?:Flyxion|Independent Researcher|avctore)\b",

    "trailing_by":
        r"\bby\s*$",

    "screenplay_credit":
        r"\b(?:written|screenplay|story)\s+by\b",

    "working_title":
        r"\bworking\s+title\b",

    "filename_underscore":
        r"_",

    "filename_slug":
        r"^[a-z0-9]+(?:-[a-z0-9]+){2,}$",

    "spaced_apostrophe":
        r"\s+[’']\s*",

    "repeated_fragment":
        r"\b(.{15,100}?)\s+(?:\d+\s+)?\1\b",

    "doi_placeholder":
        r"\bDOI\s*:|to be assigned",

    "parameter_placeholder":
        r"#\d+",

    "mathematical_cover_content":
        r"(?:sin|cos|tan)\s*[θφ]|[∑∫√]",
}

COMPILED = {
    name: re.compile(pattern, re.IGNORECASE)
    if name not in {
        "split_small_caps",
        "filename_slug",
    }
    else re.compile(pattern)
    for name, pattern in PATTERNS.items()
}

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def normalize(title):
    title = unicodedata.normalize("NFKC", title)
    return " ".join(title.split())

def flags(title):
    result = [
        name for name, pattern in COMPILED.items()
        if pattern.search(title)
    ]

    if not title.strip():
        result.append("empty_title")

    return result

files = {
    "artifacts": CHRON / "unified-chronology-v5.jsonl",
    "chronology": CHRON / "augmented-chronology-v6.jsonl",
    "manuscripts": BASE / "registry/manuscripts-v3.jsonl",
}

output = BASE / "registry/title-review"

output.mkdir(parents=True, exist_ok=True)

all_records = defaultdict(list)

for layer, path in files.items():

    records = read_jsonl(path)

    print(layer, len(records))

    for r in records:

        title = normalize(r.get("title") or "")

        all_records[title].append({
            "layer": layer,
            "manuscript_id": r.get("manuscript_id"),
            "artifact_id": r.get("artifact_id"),
            "artifact_ids": r.get("artifact_ids", []),
            "date": (
                r.get("date")
                or r.get("chronological_start")
            ),
        })

review = []

for title, occurrences in sorted(all_records.items()):

    problems = flags(title)

    if not problems:
        continue

    review.append({
        "title": title,
        "flags": problems,
        "occurrences": occurrences,
        "corrected_title": None,
    })

with (output / "title-review.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for r in review:
        f.write(
            json.dumps(r, ensure_ascii=False) + "\n"
        )

with (output / "title-review.tsv").open(
    "w", encoding="utf-8", newline=""
) as f:

    writer = csv.writer(f, delimiter="\t")

    writer.writerow([
        "flags",
        "layers",
        "original_title",
        "corrected_title",
    ])

    for r in review:

        writer.writerow([
            ",".join(r["flags"]),
            ",".join(sorted({
                x["layer"]
                for x in r["occurrences"]
            })),
            r["title"],
            "",
        ])

print()
print("Distinct titles examined:", len(all_records))
print("Suspicious titles:", len(review))
print("Output:", output)

for r in review:
    print(
        ",".join(r["flags"]),
        r["title"],
        sep="\t",
    )
