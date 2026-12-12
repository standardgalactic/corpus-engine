#!/usr/bin/env python3

import json
import re
import hashlib
import unicodedata

from pathlib import Path

HOME = Path.home()
CHRON = HOME / "corpus-inventory/chronology"
BASE = Path("experiments/comprehensive-topic-geometry")
REG = BASE / "registry"

OLD = (
    "2834 Constraint, Projection, and Reachability "
    "1520A Geometric Theory of Cognition, Meaning, "
    "and Complex Systems"
)

NEW = (
    "Constraint, Projection, and Reachability: "
    "A Geometric Theory of Cognition, Meaning, "
    "and Complex Systems"
)

EVIDENCE = (
    HOME / "flyxion-corpus/imports/local/"
    "cpr-textbook/monograph/front/titlepage.tex"
)

def normalize(title):
    return " ".join(re.findall(
        r"\w+",
        unicodedata.normalize("NFKC", title).casefold()
    ))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

correction = {
    "previous_title": OLD,
    "corrected_title": NEW,
    "manuscript_id_prefix": "321ba85d37df8c69",
    "decision_basis": "explicit_titlepage_verification",
    "error_type": "typographic_argument_contamination",
    "evidence_path": str(EVIDENCE),
    "evidence_sha256": sha(EVIDENCE),
    "preserve_manuscript_identity": True,
    "preserve_text_hashes": True,
}

ledger = CHRON / "artifacts/authorial-title-corrections.jsonl"

existing = (
    list(map(json.loads, ledger.open()))
    if ledger.exists() else []
)

if not any(
    r.get("previous_title") == OLD
    for r in existing
):
    with ledger.open("a", encoding="utf-8") as f:
        f.write(json.dumps(correction, ensure_ascii=False) + "\n")

def replace_titles(value):
    if isinstance(value, str):
        return NEW if value == OLD else value

    if isinstance(value, list):
        return [replace_titles(v) for v in value]

    if isinstance(value, dict):
        return {
            k: replace_titles(v)
            for k, v in value.items()
        }

    return value

targets = [
    (
        CHRON / "derived/unified-chronology-v5.jsonl",
        CHRON / "derived/unified-chronology-v6.jsonl",
    ),
    (
        CHRON / "derived/augmented-chronology-v6.jsonl",
        CHRON / "derived/augmented-chronology-v7.jsonl",
    ),
    (
        REG / "manuscripts-v2.jsonl",
        REG / "manuscripts-v3.jsonl",
    ),
]

for source, destination in targets:

    records = list(map(json.loads, source.open()))
    corrected = []
    count = 0

    for original in records:

        record = replace_titles(original)

        if record != original:

            count += 1

            if original.get("title") == OLD:
                record["previous_title"] = OLD
                record["authorial_title_correction"] = correction

                if "normalized_title" in record:
                    record["normalized_title"] = normalize(NEW)

        if source.name == "manuscripts-v2.jsonl":
            record["version"] = "canonical-manuscript-registry-v3"

        corrected.append(record)

    temporary = destination.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        for record in corrected:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(destination)

    print(
        destination.name,
        "records:", len(corrected),
        "corrected:", count,
        "sha256:", sha(destination),
    )

print("\nCorrection ledger:", ledger)
