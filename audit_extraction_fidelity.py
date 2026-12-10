#!/usr/bin/env python3

import hashlib
import json
import random
import re
import statistics

from collections import Counter, defaultdict
from pathlib import Path


ENGINE = Path(__file__).resolve().parent

from corpus_configuration import inventory_directory

ROOT = inventory_directory()

OUTPUT = ROOT / "fidelity-audit"
OUTPUT.mkdir(exist_ok=True)

SEED = 42

FIELDS = [
    "abstract",
    "introduction",
    "body",
    "conclusion",
]

rng = random.Random(SEED)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [
            json.loads(line)
            for line in stream
            if line.strip()
        ]


def write_json(path, data):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )


def words(text):
    return len(text.split())


def normalize(text):
    return re.sub(
        r"\s+",
        " ",
        text.casefold(),
    ).strip()


def digest(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


documents = read_jsonl(ROOT / "documents.jsonl")

eligible = [
    record
    for record in documents
    if record["structurally_eligible"]
]

excluded = [
    record
    for record in documents
    if record["abstract"]
    and not record["structurally_eligible"]
]

mapping = json.loads(
    (ROOT / "family-to-leakage-group.json").read_text()
)

diagnostics = []

# Commands that are relatively unlikely to be
# intentional mathematical notation.

structural_commands = re.compile(
    r"\\(?:documentclass|usepackage|"
    r"begin|end|section|subsection|"
    r"maketitle|bibliography|"
    r"includegraphics|newcommand)\b"
)


for record in eligible:

    texts = {
        field: record.get(field) or ""
        for field in FIELDS
    }

    counts = {
        field: words(text)
        for field, text in texts.items()
    }

    flags = []

    if counts["abstract"] < 40:
        flags.append("short_abstract")

    if counts["introduction"] < 100:
        flags.append("short_introduction")

    if counts["conclusion"] < 80:
        flags.append("short_conclusion")

    if counts["body"] < 300:
        flags.append("short_body")

    if not record.get("author"):
        flags.append("missing_author_metadata")

    elif "flyxion" not in record["author"].casefold():
        flags.append("authorship_requires_review")

    if counts["introduction"] > counts["body"]:
        flags.append("introduction_longer_than_body")

    if counts["conclusion"] > counts["body"]:
        flags.append("conclusion_longer_than_body")

    residual_commands = {}

    for field, text in texts.items():

        matches = structural_commands.findall(text)

        if matches:
            residual_commands[field] = len(matches)

    if residual_commands:
        flags.append("residual_structural_commands")

    duplicated_sections = []

    for i, field_a in enumerate(FIELDS):
        for field_b in FIELDS[i + 1:]:

            a = normalize(texts[field_a])
            b = normalize(texts[field_b])

            if a and a == b:
                duplicated_sections.append(
                    [field_a, field_b]
                )

    if duplicated_sections:
        flags.append("identical_section_content")

    diagnostics.append({
        "document_id": record["id"],
        "provisional_family_id":
            record["provisional_family_id"],
        "leakage_group_id":
            mapping[record["provisional_family_id"]],
        "title": record["title"],
        "author": record["author"],
        "paths": record["paths"],
        "word_counts": counts,
        "section_sha256": {
            field: digest(text)
            for field, text in texts.items()
        },
        "residual_structural_commands":
            residual_commands,
        "duplicated_sections":
            duplicated_sections,
        "flags": flags,
        "flag_count": len(flags),
    })


diagnostics.sort(
    key=lambda record: (
        -record["flag_count"],
        record["document_id"],
    )
)

write_json(
    OUTPUT / "automated-diagnostics.json",
    diagnostics,
)


# Sample distinct leakage groups, not individual
# manuscript versions.

groups = defaultdict(list)

for record in eligible:
    group = mapping[
        record["provisional_family_id"]
    ]
    groups[group].append(record)


sampled_groups = rng.sample(
    sorted(groups),
    min(30, len(groups)),
)

random_sample = []

for group in sampled_groups:

    versions = sorted(
        groups[group],
        key=lambda record: record["id"],
    )

    random_sample.append(
        rng.choice(versions)
    )


# Additional targeted diagnostic sample.
# This is not part of the random sample.

by_id = {
    record["id"]: record
    for record in documents
}

sampled_ids = {
    record["id"]
    for record in random_sample
}

targeted_sample = [
    by_id[record["document_id"]]
    for record in diagnostics
    if record["flag_count"] > 0
    and record["document_id"] not in sampled_ids
][:10]


# Inspect abstract-bearing excluded manuscripts.

excluded_sample = rng.sample(
    sorted(
        excluded,
        key=lambda record: record["id"],
    ),
    min(10, len(excluded)),
)


def review_record(record, sampling_method):

    return {
        "document_id": record["id"],
        "sampling_method": sampling_method,
        "title": record["title"],
        "author": record["author"],
        "paths": record["paths"],
        "source_start_line":
            record.get("source_start_line"),
        "source_end_line":
            record.get("source_end_line"),
        "structurally_eligible":
            record["structurally_eligible"],
        "exclusion_reasons":
            record["exclusion_reasons"],
        "review": {
            "document_boundary_correct": None,
            "title_correct": None,
            "authorship_verified": None,
            "abstract_faithful": None,
            "introduction_faithful": None,
            "conclusion_faithful": None,
            "body_faithful": None,
            "mathematical_content_preserved": None,
            "eligibility_correct": None,
            "material_extraction_error": None,
            "notes": "",
            "review_status": "pending",
        },
    }


queue = [
    review_record(record, "random_leakage_group")
    for record in random_sample
]

queue += [
    review_record(record, "targeted_diagnostic")
    for record in targeted_sample
]

queue += [
    review_record(record, "random_excluded_record")
    for record in excluded_sample
]

queue_path = OUTPUT / "manual-review-queue.json"

# Avoid overwriting completed manual judgements.

if not queue_path.exists():
    write_json(queue_path, queue)
else:
    print(
        "Existing manual review queue preserved."
    )


flag_counts = Counter(
    flag
    for record in diagnostics
    for flag in record["flags"]
)

summary = {
    "audit_version": "1.0",
    "random_seed": SEED,
    "eligible_documents": len(eligible),
    "eligible_leakage_groups": len(groups),
    "abstract_bearing_excluded_documents":
        len(excluded),
    "documents_with_diagnostic_flags": sum(
        record["flag_count"] > 0
        for record in diagnostics
    ),
    "diagnostic_flag_counts": dict(
        flag_counts.most_common()
    ),
    "section_word_counts": {
        field: {
            "minimum": min(
                record["word_counts"][field]
                for record in diagnostics
            ),
            "median": statistics.median(
                record["word_counts"][field]
                for record in diagnostics
            ),
            "maximum": max(
                record["word_counts"][field]
                for record in diagnostics
            ),
        }
        for field in FIELDS
    },
    "proposed_random_eligible_sample":
        len(random_sample),
    "proposed_targeted_sample":
        len(targeted_sample),
    "proposed_random_excluded_sample":
        len(excluded_sample),
    "extraction_fidelity_verified": False,
    "confirmatory_sample_selected": False,
}

write_json(
    OUTPUT / "fidelity-audit-summary.json",
    summary,
)

print(json.dumps(summary, indent=2))

print("\nMost heavily flagged documents:\n")

for record in diagnostics[:20]:
    print(record["title"])
    print("  " + ", ".join(record["flags"]))
    print()
