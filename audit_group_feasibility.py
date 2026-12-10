#!/usr/bin/env python3

import json

from collections import defaultdict

from corpus_configuration import inventory_directory


ROOT = inventory_directory()

OUTPUT = ROOT / "fidelity-audit"
OUTPUT.mkdir(exist_ok=True)

mapping = json.loads(
    (ROOT / "family-to-leakage-group.json").read_text(
        encoding="utf-8"
    )
)

groups = defaultdict(list)


with (ROOT / "eligible-documents.jsonl").open(
    encoding="utf-8"
) as stream:

    for line in stream:

        record = json.loads(line)

        family_id = record["provisional_family_id"]

        if family_id not in mapping:
            raise KeyError(
                f"No leakage group for family {family_id}"
            )

        group_id = mapping[family_id]

        counts = {
            field: len(
                (record.get(field) or "").split()
            )
            for field in [
                "abstract",
                "introduction",
                "conclusion",
                "body",
            ]
        }

        budget = counts["abstract"]

        groups[group_id].append({
            "document_id": record["id"],
            "title": record["title"],
            "author": record["author"],
            "word_counts": counts,
            "E_feasible": (
                counts["introduction"] >= budget
            ),
            "F_feasible": (
                counts["conclusion"] >= budget
            ),
            "J1_feasible": (
                counts["body"] >= budget
            ),
        })


results = []

for group_id, versions in sorted(groups.items()):

    any_E = any(
        v["E_feasible"] for v in versions
    )

    any_F = any(
        v["F_feasible"] for v in versions
    )

    any_joint = any(
        v["E_feasible"] and v["F_feasible"]
        for v in versions
    )

    all_joint = all(
        v["E_feasible"] and v["F_feasible"]
        for v in versions
    )

    results.append({
        "leakage_group_id": group_id,
        "version_count": len(versions),
        "any_E": any_E,
        "any_F": any_F,
        "any_joint_E_F": any_joint,
        "all_versions_joint_E_F": all_joint,
        "version_dependent_joint_feasibility": (
            any_joint and not all_joint
        ),
        "versions": versions,
    })


summary = {
    "measurement_unit": "whitespace_delimited_words",

    "eligible_document_versions": sum(
        len(versions)
        for versions in groups.values()
    ),

    "groups": len(results),

    "groups_with_E": sum(
        r["any_E"] for r in results
    ),

    "groups_with_F": sum(
        r["any_F"] for r in results
    ),

    "groups_with_joint_E_F": sum(
        r["any_joint_E_F"] for r in results
    ),

    "groups_all_versions_joint_E_F": sum(
        r["all_versions_joint_E_F"] for r in results
    ),

    "groups_without_E": sum(
        not r["any_E"] for r in results
    ),

    "groups_without_F": sum(
        not r["any_F"] for r in results
    ),

    "groups_without_joint_E_F": sum(
        not r["any_joint_E_F"] for r in results
    ),

    "groups_version_dependent_joint_feasibility": sum(
        r["version_dependent_joint_feasibility"]
        for r in results
    ),

    "canonical_versions_selected": False,
    "tokenizer_feasibility_verified": False,
}


def write_json(name, data):

    path = OUTPUT / name
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


write_json("group-feasibility.json", results)

write_json("group-feasibility-summary.json", summary)

print(json.dumps(summary, indent=2))
