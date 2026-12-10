#!/usr/bin/env python3

import hashlib
import json

from collections import Counter
from pathlib import Path


ROOT = Path(
    "experiments/representational-sufficiency"
)

OLD = ROOT / "inventory-v2"
NEW = ROOT / "inventory-v3"

OUTPUT = NEW / "differential-validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "title",
    "author",
    "date",
    "abstract",
    "introduction",
    "body",
    "conclusion",
    "document_text",
    "document_latex",
]


def digest(value):

    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def inventory(directory):

    records = {}

    with (directory / "documents.jsonl").open(
        encoding="utf-8"
    ) as stream:

        for line in stream:

            record = json.loads(line)
            identifier = record["id"]

            if identifier in records:
                raise ValueError(
                    f"Duplicate document ID: {identifier}"
                )

            records[identifier] = {
                "title": record["title"],
                "author": record["author"],
                "paths": record["paths"],
                "file_sha256": record["file_sha256"],
                "eligible":
                    record["structurally_eligible"],
                "exclusion_reasons":
                    record["exclusion_reasons"],
                "hashes": {
                    field: digest(record.get(field))
                    for field in FIELDS
                },
                "word_counts": {
                    field: len(
                        (record.get(field) or "").split()
                    )
                    for field in [
                        "abstract",
                        "introduction",
                        "body",
                        "conclusion",
                    ]
                },
                "section_roles": [
                    {
                        "heading": section["heading"],
                        "role": section["role"],
                        "start_line":
                            section.get("start_line"),
                        "end_line":
                            section.get("end_line"),
                    }
                    for section in record["sections"]
                ],
            }

    return records


print("Reading inventory v2...", flush=True)
old = inventory(OLD)

print("Reading inventory v3...", flush=True)
new = inventory(NEW)

old_ids = set(old)
new_ids = set(new)

common = sorted(old_ids & new_ids)

field_changes = Counter()
eligibility_transitions = Counter()
exclusion_changes = Counter()

changed_records = []
eligibility_changes = []
section_changes = []

for identifier in common:

    a = old[identifier]
    b = new[identifier]

    changed_fields = [
        field
        for field in FIELDS
        if a["hashes"][field] != b["hashes"][field]
    ]

    field_changes.update(changed_fields)

    transition = (
        f'{a["eligible"]}->{b["eligible"]}'
    )

    eligibility_transitions[transition] += 1

    old_reasons = set(a["exclusion_reasons"])
    new_reasons = set(b["exclusion_reasons"])

    for reason in new_reasons - old_reasons:
        exclusion_changes[f"added:{reason}"] += 1

    for reason in old_reasons - new_reasons:
        exclusion_changes[f"removed:{reason}"] += 1

    sections_changed = (
        a["section_roles"] != b["section_roles"]
    )

    paths_changed = (
        sorted(a["paths"]) != sorted(b["paths"])
    )

    source_hash_changed = (
        a["file_sha256"] != b["file_sha256"]
    )

    entry = {
        "document_id": identifier,
        "title": b["title"],
        "paths": b["paths"],
        "changed_fields": changed_fields,
        "old_word_counts": a["word_counts"],
        "new_word_counts": b["word_counts"],
        "old_eligible": a["eligible"],
        "new_eligible": b["eligible"],
        "old_exclusion_reasons":
            a["exclusion_reasons"],
        "new_exclusion_reasons":
            b["exclusion_reasons"],
        "section_structure_changed":
            sections_changed,
        "source_paths_changed": paths_changed,
        "source_hash_changed": source_hash_changed,
    }

    if (
        changed_fields
        or sections_changed
        or paths_changed
        or source_hash_changed
        or old_reasons != new_reasons
        or a["eligible"] != b["eligible"]
    ):
        changed_records.append(entry)

    if a["eligible"] != b["eligible"]:
        eligibility_changes.append(entry)

    if sections_changed:

        section_changes.append({
            "document_id": identifier,
            "title": b["title"],
            "paths": b["paths"],
            "old_sections": a["section_roles"],
            "new_sections": b["section_roles"],
        })


old_audit = json.loads(
    (OLD / "eligibility-audit.json").read_text()
)

new_audit = json.loads(
    (NEW / "eligibility-audit.json").read_text()
)

summary = {
    "comparison_version": "1.0",
    "old_parser_version":
        old_audit["parser_version"],
    "new_parser_version":
        new_audit["parser_version"],
    "old_parser_fingerprint":
        old_audit["parser_fingerprint"],
    "new_parser_fingerprint":
        new_audit["parser_fingerprint"],
    "old_document_count": len(old),
    "new_document_count": len(new),
    "common_document_ids": len(common),
    "removed_document_ids":
        len(old_ids - new_ids),
    "added_document_ids":
        len(new_ids - old_ids),
    "unchanged_common_records":
        len(common) - len(changed_records),
    "changed_common_records":
        len(changed_records),
    "field_changes": {
        field: field_changes[field]
        for field in FIELDS
    },
    "section_structure_changes":
        len(section_changes),
    "source_path_changes": sum(
        r["source_paths_changed"]
        for r in changed_records
    ),
    "source_hash_changes": sum(
        r["source_hash_changed"]
        for r in changed_records
    ),
    "eligibility_transitions":
        dict(eligibility_transitions),
    "exclusion_reason_changes":
        dict(exclusion_changes),
    "old_extraction_failures":
        old_audit.get("extraction_failures"),
    "new_extraction_failures":
        new_audit.get("extraction_failures"),
    "differential_validation_reviewed": False,
    "confirmatory_sample_selected": False,
}


def write(name, data):

    (OUTPUT / name).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


write("comparison-summary.json", summary)
write("changed-records.json", changed_records)
write("eligibility-transitions.json", eligibility_changes)
write("section-structure-changes.json", section_changes)

write(
    "removed-documents.json",
    [
        {
            "document_id": identifier,
            "title": old[identifier]["title"],
            "paths": old[identifier]["paths"],
        }
        for identifier in sorted(old_ids - new_ids)
    ],
)

write(
    "added-documents.json",
    [
        {
            "document_id": identifier,
            "title": new[identifier]["title"],
            "paths": new[identifier]["paths"],
        }
        for identifier in sorted(new_ids - old_ids)
    ],
)

print(json.dumps(summary, indent=2))

print("\nEligibility transitions:\n")

for record in eligibility_changes:

    print(record["title"])

    print(
        f'  {record["old_eligible"]}'
        f' -> {record["new_eligible"]}'
    )

    print(
        "  Changed fields:",
        ", ".join(record["changed_fields"]),
    )

    print(
        "  Previous exclusions:",
        record["old_exclusion_reasons"],
    )

    print(
        "  Current exclusions:",
        record["new_exclusion_reasons"],
    )

    print()
