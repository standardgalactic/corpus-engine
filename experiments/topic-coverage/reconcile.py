#!/usr/bin/env python3

import json
import csv
import re
import unicodedata

from pathlib import Path
from collections import defaultdict, Counter

HOME = Path.home()

OLD = Path(
    "embeddings/nomic-embed-text/v1/abstracts.json"
)

INV = HOME / "corpus-inventory/chronology/derived"

OUT = Path("experiments/topic-coverage")

old = json.loads(OLD.read_text())

artifacts = {
    r["artifact_id"]: r
    for r in map(
        json.loads,
        (INV / "unified-chronology-v5.jsonl").open()
    )
}

groups = list(map(
    json.loads,
    (INV / "augmented-chronology-v5.jsonl").open()
))

def normalize(title):
    return " ".join(re.findall(
        r"\w+",
        unicodedata.normalize(
            "NFKC", title or ""
        ).casefold()
    ))

def path_keys(path):
    path = str(path)

    keys = {path}

    for prefix in (
        "sources/standardgalactic/",
        "imports/local/",
        "imports/remote/",
    ):
        if prefix in path:
            keys.add(path.split(prefix, 1)[1])

    return keys

by_id = defaultdict(set)
by_title = defaultdict(set)
by_path = defaultdict(set)

for i, record in enumerate(old):

    if record.get("id"):
        by_id[record["id"]].add(i)

    title = normalize(record.get("title"))

    if title:
        by_title[title].add(i)

    for path in record.get("paths", []):
        for key in path_keys(path):
            by_path[key].add(i)

results = []
counts = Counter()
matched_old = set()

for group in groups:

    if "parameterized_title" in group.get(
        "structural_review_flags", []
    ):
        counts["structural_groups_skipped"] += 1
        continue

    id_matches = set()
    title_matches = set()
    path_matches = set()

    titles = [
        group.get("title", ""),
        *group.get("title_variants", [])
    ]

    for aid in group["artifact_ids"]:

        record = artifacts[aid]

        if record.get("document_id"):
            id_matches.update(
                by_id[record["document_id"]]
            )

        titles.append(record.get("title", ""))

        for path in record.get("paths", []):
            for key in path_keys(path):
                path_matches.update(by_path[key])

    for title in titles:

        key = normalize(title)

        if key:
            title_matches.update(by_title[key])

    if id_matches:
        status = "document_id_match"
        selected = id_matches

    elif title_matches:
        status = "title_match"
        selected = title_matches

    elif path_matches:
        status = "path_only_candidate"
        selected = path_matches

    else:
        status = "not_located"
        selected = set()

    matched_old.update(selected)

    counts[status] += 1

    results.append({
        "title": group.get("title", ""),
        "date": group.get("chronological_start"),
        "status": status,
        "artifact_ids": group["artifact_ids"],
        "source_records": group.get("source_records", 0),
        "pdf_artifacts": group.get("pdf_artifacts", 0),
        "old_embedding_ids": [
            old[i]["id"] for i in sorted(selected)
        ],
        "id_matches": sorted(id_matches),
        "title_matches": sorted(title_matches),
        "path_matches": sorted(path_matches),
    })

results.sort(key=lambda r: (
    r["date"] or "9999",
    r["title"] or ""
))

with (OUT / "coverage.jsonl").open("w") as f:
    for record in results:
        f.write(json.dumps(
            record, ensure_ascii=False
        ) + "\n")

def write_tsv(filename, records):

    with (OUT / filename).open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.writer(f, delimiter="\t")

        writer.writerow([
            "date",
            "title",
            "status",
            "sources",
            "pdfs",
        ])

        for r in records:
            writer.writerow([
                r["date"] or "",
                r["title"],
                r["status"],
                r["source_records"],
                r["pdf_artifacts"],
            ])

write_tsv("coverage.tsv", results)

write_tsv(
    "omitted-manuscripts.tsv",
    [
        r for r in results
        if r["status"] == "not_located"
    ]
)

write_tsv(
    "uncertain-matches.tsv",
    [
        r for r in results
        if r["status"] == "path_only_candidate"
    ]
)

unmatched = [
    r for i, r in enumerate(old)
    if i not in matched_old
]

with (OUT / "unmatched-old-records.jsonl").open("w") as f:
    for r in unmatched:
        f.write(json.dumps(
            r, ensure_ascii=False
        ) + "\n")

omitted = [
    r for r in results
    if r["status"] == "not_located"
]

summary = {
    "old_embedding_records": len(old),
    "bibliographic_groups_examined": len(results),
    "coverage_status": dict(counts),
    "old_embedding_records_matched": len(matched_old),
    "old_embedding_records_unmatched": len(unmatched),
    "omitted_groups_by_year": dict(sorted(Counter(
        r["date"][:4] if r["date"] else "undated"
        for r in omitted
    ).items())),
    "omitted_groups_with_sources": sum(
        r["source_records"] > 0 for r in omitted
    ),
    "omitted_groups_without_sources": sum(
        r["source_records"] == 0 for r in omitted
    ),
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))
