#!/usr/bin/env python3

import json
import re
from pathlib import Path

from summarize import atomic_json

SOURCE = Path("named-clusters")
METADATA = Path("metadata")

OVERRIDES = METADATA / "cluster-name-overrides.json"

METADATA.mkdir(exist_ok=True)


def normalize_key(text):
    text = re.sub(r"[‐‑‒–—−]", "-", text)
    return " ".join(text.casefold().split())


overrides = {
    normalize_key(k): v
    for k, v in json.loads(
        OVERRIDES.read_text()
    ).items()
}

spelling = {
    "Modeling": "Modelling",
    "Behavior": "Behaviour",
    "Behavioral": "Behavioural",
    "Optimization": "Optimisation",
    "Minimization": "Minimisation",
    "Organization": "Organisation",
    "Organizing": "Organising",
    "Generalization": "Generalisation",
    "Labor": "Labour",
    "Rigor": "Rigour",
    "Centered": "Centred",
    "Center": "Centre",
    "Judgment": "Judgement",
}

stylistic_pattern = re.compile(
    r"\b(nexus|tapestry|landscape|synergy|"
    r"frontier|odyssey|vintage|crossroads|"
    r"supremacy|collabarchitect)\b|centric",
    re.IGNORECASE,
)

epistemic_pattern = re.compile(
    r"UFO|propulsion|antigravity|over.unity|"
    r"perpetual motion|electrogravit|reactionless|"
    r"excess efficiency|exotic physics",
    re.IGNORECASE,
)

stylistic_review = []
epistemic_review = []
preferred_names = set()
changes = []

total = 0
corrected = 0

for path in sorted(SOURCE.rglob("*.json")):

    record = json.loads(path.read_text())

    if "name" not in record:
        continue

    total += 1
    original = record["name"]

    preferred = overrides.get(
        normalize_key(original),
        original,
    )

    preferred = preferred.replace("&", " and ")
    preferred = " ".join(preferred.split())

    for american, canadian in spelling.items():
        preferred = re.sub(
            r"\b" + american + r"\b",
            canadian,
            preferred,
        )

    record["preferred_name"] = preferred

    record["name_status"] = (
        "editorial_override"
        if preferred != original
        else "generated"
    )

    record["epistemic_review_required"] = bool(
        epistemic_pattern.search(original)
    )

    atomic_json(path, record)

    preferred_names.add(preferred)

    if preferred != original:

        corrected += 1

        changes.append(
            f"{original} -> {preferred}"
        )

    if stylistic_pattern.search(preferred):

        stylistic_review.append(
            f"{preferred}\t{path}"
        )

    if record["epistemic_review_required"]:

        epistemic_review.append("\t".join([
            str(record.get("collection", "")),
            str(record.get("resolution", "")),
            str(record.get("cluster", "")),
            str(record.get("size", "")),
            original,
            preferred,
            str(path),
        ]))


def write_lines(filename, lines):

    target = METADATA / filename

    target.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )


write_lines(
    "preferred-cluster-names.txt",
    sorted(preferred_names, key=str.casefold),
)

write_lines(
    "cluster-name-changes.txt",
    sorted(set(changes), key=str.casefold),
)

write_lines(
    "cluster-name-editorial-review.txt",
    stylistic_review,
)

write_lines(
    "epistemic-review-queue.tsv",
    [
        "collection\tresolution\tcluster\tsize\t"
        "original_name\tpreferred_name\tpath"
    ] + epistemic_review,
)

print("CLUSTER NAME NORMALIZATION")
print("=" * 60)

for change in sorted(set(changes), key=str.casefold):
    print(change)

print()
print(f"Editorial dictionary: {len(overrides)} entries")
print(f"Cluster records processed: {total}")
print(f"Cluster records corrected: {corrected}")
print(f"Distinct preferred names: {len(preferred_names)}")
print(f"Unresolved stylistic flags: {len(stylistic_review)}")
print(f"Epistemic review records: {len(epistemic_review)}")
print()
print("Reports saved in metadata/")
