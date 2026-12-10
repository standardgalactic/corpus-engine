#!/usr/bin/env python3

import hashlib
import json
import re

from collections import Counter
from datetime import date
from pathlib import Path

from corpus_configuration import inventory_directory


ROOT = inventory_directory()
POLICY_VERSION = "1.0-provisional"

MONTHS = {
    name.lower(): i
    for i, name in enumerate(
        [
            "January", "February", "March",
            "April", "May", "June",
            "July", "August", "September",
            "October", "November", "December",
        ],
        1,
    )
}


def parse_date(value):
    value = str(value or "").strip()

    match = re.fullmatch(
        r"(\d{4})-(\d{2})-(\d{2})",
        value,
    )

    if match:
        try:
            return date(
                *map(int, match.groups())
            ).isoformat()
        except ValueError:
            return ""

    match = re.fullmatch(
        r"([A-Za-z]+)\s+(\d{4})",
        value,
    )

    if match:
        month = MONTHS.get(
            match.group(1).lower()
        )

        if month:
            return (
                f"{match.group(2)}-{month:02d}"
            )

    return ""


def author_status(value):
    value = str(value or "").strip()

    if re.search(
        r"\bFlyxion\b", value, re.I
    ):
        return "explicit"

    if re.search(
        r"\bFkyxion\b", value, re.I
    ):
        return "known_typographical_variant"

    if not value:
        return "missing"

    return "unverified"


def substantive_words(record):
    return sum(
        len(record.get(section, "").split())
        for section in (
            "introduction",
            "body",
            "conclusion",
        )
    )


def selection_key(record):
    status = author_status(
        record.get("author")
    )

    attribution_rank = {
        "explicit": 3,
        "known_typographical_variant": 3,
        "unverified": 1,
        "missing": 0,
    }[status]

    return (
        attribution_rank,
        parse_date(record.get("date")),
        substantive_words(record),
        record["id"],
    )


def write_json(path, data):
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def main():
    records = {}

    with (
        ROOT / "eligible-documents.jsonl"
    ).open(encoding="utf-8") as handle:

        for line in handle:
            record = json.loads(line)

            records[record["id"]] = {
                "id": record["id"],
                "title": record.get("title"),
                "author": record.get("author"),
                "date": record.get("date"),
                "paths": record.get("paths", []),
                "word_counts": record.get(
                    "word_counts", {}
                ),
                "substantive_words":
                    substantive_words(record),
            }

    registry = json.loads(
        (
            ROOT /
            "consolidated-family-registry.json"
        ).read_text(encoding="utf-8")
    )

    selected = []
    seen = set()

    for group in registry:

        candidates = [
            records[v["document_id"]]
            for v in group["versions"]
        ]

        if not candidates:
            raise RuntimeError(
                "Empty leakage group"
            )

        for candidate in candidates:
            if candidate["id"] in seen:
                raise RuntimeError(
                    "Document assigned more "
                    "than once: "
                    + candidate["id"]
                )

            seen.add(candidate["id"])

        def rank(record):
            return (
                selection_key(record)[:2]
                + (
                    record["substantive_words"],
                    record["id"],
                )
            )

        candidates.sort(
            key=rank,
            reverse=True,
        )

        chosen = candidates[0]

        selected.append({
            "leakage_group_id":
                group["leakage_group_id"],
            "document_id": chosen["id"],
            "title": chosen["title"],
            "author": chosen["author"],
            "date": chosen["date"],
            "paths": chosen["paths"],
            "word_counts":
                chosen["word_counts"],
            "substantive_words":
                chosen["substantive_words"],
            "authorship_status":
                author_status(chosen["author"]),
            "candidate_count":
                len(candidates),
            "candidate_document_ids": [
                r["id"] for r in candidates
            ],
            "selection_policy":
                POLICY_VERSION,
            "selection_status":
                "automated_provisional",
            "manuscript_identity_verified":
                False,
            "canonical_status_verified":
                False,
        })

    if seen != set(records):
        raise RuntimeError(
            "Registry does not cover the "
            "eligible document population"
        )

    selected.sort(
        key=lambda r: r["leakage_group_id"]
    )

    fingerprint = hashlib.sha256(
        json.dumps(
            selected,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    audit = {
        "policy_version": POLICY_VERSION,
        "inventory": ROOT.name,
        "eligible_versions": len(records),
        "leakage_groups": len(registry),
        "selected_representatives":
            len(selected),
        "unselected_versions":
            len(records) - len(selected),
        "authorship_status_counts": dict(
            Counter(
                r["authorship_status"]
                for r in selected
            )
        ),
        "multiple_candidate_groups": sum(
            r["candidate_count"] > 1
            for r in selected
        ),
        "population_sha256": fingerprint,
        "manual_review_performed": False,
        "representation_feasibility_used":
            False,
        "confirmatory_population_frozen":
            False,
    }

    write_json(
        ROOT / "selected-manuscripts.json",
        selected,
    )

    write_json(
        ROOT / "manuscript-selection-audit.json",
        audit,
    )

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
