#!/usr/bin/env python3

import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

BASE = Path("experiments/comprehensive-topic-geometry")
REGISTRY = BASE / "registry"

ORIGINAL = REGISTRY / "manuscripts-v1.jsonl"
RECOVERY = REGISTRY / "modular-recovery-v1.jsonl"
OUTPUT = REGISTRY / "manuscripts-v2.jsonl"

def load(path):
    return list(map(json.loads, path.open()))

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manuscripts = load(ORIGINAL)
recovered = load(RECOVERY)

by_group = defaultdict(list)

for r in recovered:

    if r["status"] not in {
        "complete_dependency_resolution",
        "partial_dependency_resolution",
    }:
        continue

    if r.get("words", 0) < 100:
        continue

    path = Path(r["text_path"])

    if sha256_file(path) != r["text_sha256"]:
        raise RuntimeError(
            f"Recovered text hash mismatch: {path}"
        )

    flags = r.get("quality_flags", [])

    candidate = {
        "artifact_id": r["artifact_id"],
        "document_id": r["document_id"],
        "representation": "latex_expanded_fulltext",
        "priority": 2 if not flags else 5,
        "text_path": r["text_path"],
        "text_sha256": r["text_sha256"],
        "words": r["words"],
        "quality_flags": flags,
        "dependency_count": r["dependency_count"],
        "expanded_latex_path":
            r["expanded_latex_path"],
        "expanded_latex_sha256":
            r["expanded_latex_sha256"],
        "completeness_verified": False,
        "exact_compilation_verified": False,
    }

    by_group[r["manuscript_id"]].append(candidate)

changes = []

for group in manuscripts:

    group["version"] = "canonical-manuscript-registry-v2"

    additions = by_group.get(
        group["manuscript_id"], []
    )

    if not additions:
        continue

    previous = group["selected"]

    candidates = list(group["alternatives"])

    if previous:
        candidates.append(previous)

    candidates.extend(additions)

    candidates.sort(key=lambda c: (
        c["priority"],
        -c["words"],
        c["artifact_id"],
        c["representation"],
    ))

    selected = candidates[0]

    previous_status = group["status"]

    if selected["quality_flags"]:
        status = "text_requires_review"

    elif selected["representation"] in {
        "latex_abstract",
        "latex_introduction",
    }:
        status = "partial_text"

    else:
        status = "fulltext_candidate"

    group["selected"] = selected
    group["alternatives"] = candidates[1:]
    group["status"] = status

    if selected != previous:

        group["previous_selected"] = previous

        changes.append({
            "title": group["title"],
            "previous_status": previous_status,
            "new_status": status,
            "previous_words": (
                previous["words"] if previous else 0
            ),
            "new_words": selected["words"],
            "representation":
                selected["representation"],
        })

assert len(manuscripts) == len(load(ORIGINAL))

with OUTPUT.open("w", encoding="utf-8") as f:

    for group in manuscripts:

        f.write(json.dumps(
            group, ensure_ascii=False
        ) + "\n")

remaining = [
    r for r in manuscripts
    if r["status"] != "fulltext_candidate"
]

with (REGISTRY / "remaining-recovery-v2.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for group in remaining:
        f.write(json.dumps(
            group, ensure_ascii=False
        ) + "\n")

selected = [
    r["selected"]
    for r in manuscripts
    if r["selected"]
]

summary = {
    "version": "canonical-manuscript-registry-v2",
    "analytical_population": len(manuscripts),
    "coverage": dict(Counter(
        r["status"] for r in manuscripts
    )),
    "selected_representations": dict(Counter(
        r["representation"] for r in selected
    )),
    "selected_words": sum(
        r["words"] for r in selected
    ),
    "selected_unique_texts": len({
        r["text_sha256"] for r in selected
    }),
    "manuscripts_changed": len(changes),
    "words_gained": sum(
        r["new_words"] - r["previous_words"]
        for r in changes
    ),
    "original_registry_sha256": sha256_file(ORIGINAL),
    "recovery_registry_sha256": sha256_file(RECOVERY),
    "registry_sha256": sha256_file(OUTPUT),
}

(REGISTRY / "manuscripts-v2-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

(REGISTRY / "modular-recovery-changes.json").write_text(
    json.dumps(changes, indent=2, ensure_ascii=False)
    + "\n"
)

for change in changes:

    print(
        f"{change['previous_words']:>7,} -> "
        f"{change['new_words']:>7,} words  "
        f"{change['title']}"
    )

print("\n" + json.dumps(summary, indent=2))
