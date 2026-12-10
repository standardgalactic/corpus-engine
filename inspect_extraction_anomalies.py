#!/usr/bin/env python3

import json
import re
import statistics

from collections import Counter, defaultdict
from pathlib import Path


from corpus_configuration import inventory_directory

ROOT = inventory_directory()

OUTPUT = ROOT / "fidelity-audit"

FIELDS = [
    "abstract",
    "introduction",
    "body",
    "conclusion",
]

pattern = re.compile(
    r"\\(documentclass|usepackage|begin|end|"
    r"section|subsection|maketitle|bibliography|"
    r"includegraphics|newcommand)\b"
    r"(?:\s*\{([^{}]*)\})?"
)

command_counts = Counter()
command_documents = defaultdict(set)
command_sections = Counter()
examples = defaultdict(list)

length_records = []
short_conclusions = []
short_bodies = []
author_review = []

with (ROOT / "eligible-documents.jsonl").open(
    encoding="utf-8"
) as stream:

    for line in stream:

        record = json.loads(line)

        identifier = record["id"]

        counts = {
            field: len(record[field].split())
            for field in FIELDS
        }

        length_records.append({
            "document_id": identifier,
            "title": record["title"],
            "word_counts": counts,
        })

        for field in FIELDS:

            text = record[field]

            for match in pattern.finditer(text):

                command, argument = match.groups()

                if command in {"begin", "end"}:
                    label = (
                        f"\\{command}"
                        f"{{{argument or '?'}}}"
                    )
                else:
                    label = f"\\{command}"

                command_counts[label] += 1
                command_documents[label].add(identifier)
                command_sections[field] += 1

                if len(examples[label]) < 3:

                    start = max(0, match.start() - 100)
                    end = min(
                        len(text),
                        match.end() + 100,
                    )

                    examples[label].append({
                        "document_id": identifier,
                        "title": record["title"],
                        "section": field,
                        "context": text[start:end],
                    })

        if counts["conclusion"] < 80:

            short_conclusions.append({
                "document_id": identifier,
                "title": record["title"],
                "author": record["author"],
                "paths": record["paths"],
                "words": counts["conclusion"],
                "conclusion": record["conclusion"],
                "section_headings": [
                    {
                        "heading": section["heading"],
                        "role": section["role"],
                        "words": len(
                            section["text"].split()
                        ),
                    }
                    for section in record["sections"]
                ],
            })

        if counts["body"] < 300:

            short_bodies.append({
                "document_id": identifier,
                "title": record["title"],
                "paths": record["paths"],
                "word_counts": counts,
            })

        if (
            not record["author"]
            or "flyxion" not in record["author"].casefold()
        ):

            author_review.append({
                "document_id": identifier,
                "title": record["title"],
                "author": record["author"],
                "paths": record["paths"],
            })


commands = [
    {
        "command": label,
        "occurrences": count,
        "documents": len(command_documents[label]),
        "examples": examples[label],
    }
    for label, count in command_counts.most_common()
]

short_conclusions.sort(
    key=lambda record: record["words"]
)

length_feasibility = {}

for field in ["introduction", "conclusion", "body"]:

    ratios = [
        record["word_counts"][field]
        / record["word_counts"]["abstract"]
        for record in length_records
    ]

    length_feasibility[field] = {
        "shorter_than_abstract": sum(
            ratio < 1 for ratio in ratios
        ),
        "at_least_abstract_length": sum(
            ratio >= 1 for ratio in ratios
        ),
        "median_length_ratio": statistics.median(
            ratios
        ),
    }


summary = {
    "documents": len(length_records),
    "residual_command_types": len(commands),
    "residual_command_occurrences": sum(
        command_counts.values()
    ),
    "residual_commands_by_section": dict(
        command_sections
    ),
    "word_length_feasibility": length_feasibility,
    "conclusions_under_10_words": sum(
        record["words"] < 10
        for record in short_conclusions
    ),
    "conclusions_under_25_words": sum(
        record["words"] < 25
        for record in short_conclusions
    ),
    "authorship_review_records": len(author_review),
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


write("residual-command-analysis.json", commands)
write("short-conclusions.json", short_conclusions)
write("short-bodies.json", short_bodies)
write("authorship-review.json", author_review)
write("anomaly-summary.json", summary)


print(json.dumps(summary, indent=2))

print("\nMost frequent residual commands:\n")

for record in commands[:30]:

    print(
        f'{record["occurrences"]:7d} occurrences  '
        f'{record["documents"]:4d} documents  '
        f'{record["command"]}'
    )


print("\nShortest conclusions:\n")

for record in short_conclusions[:15]:

    print(f'{record["words"]:4d} words')
    print(record["title"])
    print(repr(record["conclusion"]))
    print()


print("\nAuthorship review:\n")

for record in author_review:

    print(record["title"])
    print("  Author:", repr(record["author"]))
    print("  Source:", record["paths"][0])
    print()
