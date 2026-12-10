#!/usr/bin/env python3

import difflib
import json

from collections import Counter
from pathlib import Path


ROOT = Path(
    "experiments/representational-sufficiency"
)

OLD = ROOT / "inventory-v2"
NEW = ROOT / "inventory-v3"

OUTPUT = NEW / "differential-validation"

changes = json.loads(
    (OUTPUT / "changed-records.json").read_text()
)

targets = {
    record["document_id"]: record
    for record in changes
    if record["changed_fields"]
}

FIELDS = [
    "abstract",
    "introduction",
    "body",
    "conclusion",
    "document_text",
]


def load_target_records(directory):

    records = {}

    with (directory / "documents.jsonl").open(
        encoding="utf-8"
    ) as stream:

        for line in stream:

            record = json.loads(line)
            identifier = record["id"]

            if identifier not in targets:
                continue

            records[identifier] = {
                field: record.get(field) or ""
                for field in FIELDS
            }

    return records


print("Loading affected records...", flush=True)

old = load_target_records(OLD)
new = load_target_records(NEW)

results = []

removed_tokens = Counter()
inserted_tokens = Counter()

operation_counts = Counter()

for identifier, metadata in sorted(targets.items()):

    differences = {}

    for field in FIELDS:

        if field not in metadata["changed_fields"]:
            continue

        before = old[identifier][field].split()
        after = new[identifier][field].split()

        matcher = difflib.SequenceMatcher(
            None,
            before,
            after,
            autojunk=True,
        )

        operations = []

        for tag, i, j, k, l in matcher.get_opcodes():

            if tag == "equal":
                continue

            removed = before[i:j]
            inserted = after[k:l]

            operation_counts[tag] += 1

            removed_tokens.update(removed)
            inserted_tokens.update(inserted)

            operations.append({
                "operation": tag,
                "old_position": [i, j],
                "new_position": [k, l],
                "removed_count": len(removed),
                "inserted_count": len(inserted),
                "removed": " ".join(removed),
                "inserted": " ".join(inserted),
                "preceding_context": " ".join(
                    before[max(0, i - 12):i]
                ),
                "following_context": " ".join(
                    before[j:j + 12]
                ),
            })

        differences[field] = operations

    results.append({
        "document_id": identifier,
        "title": metadata["title"],
        "paths": metadata["paths"],
        "differences": differences,
    })


summary = {
    "documents_with_textual_changes": len(results),
    "difference_operations": dict(operation_counts),
    "removed_token_occurrences": sum(
        removed_tokens.values()
    ),
    "inserted_token_occurrences": sum(
        inserted_tokens.values()
    ),
    "most_frequent_removed_tokens":
        removed_tokens.most_common(40),
    "most_frequent_inserted_tokens":
        inserted_tokens.most_common(40),
    "measurement_unit": "whitespace_delimited_words",
    "manual_difference_review_complete": False,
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


write("lexical-differences.json", results)
write("lexical-difference-summary.json", summary)

print(json.dumps(summary, indent=2))
