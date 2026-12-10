#!/usr/bin/env python3

import json
import re
from pathlib import Path

SOURCE = Path("metadata/abstracts-clean.jsonl")

records = [
    json.loads(line)
    for line in SOURCE.read_text().splitlines()
    if line.strip()
]

PROGRAMMES = {
    "RSVP":
        r"\bRSVP\b|relativistic scalar[-–— ]+vector plenum",

    "Spherepop":
        r"\bsphere\s*pop\b",

    "Adversaria":
        r"\badversaria\b",

    "CLIO":
        r"\bCLIO\b|constraint.linked inference optimizer",

    "TARTAN":
        r"\btartan\b",

    "MEM|8":
        r"\bmem\s*[|]\s*8\b",

    "Polyxan":
        r"\bpolyxan\b",

    "Playcosm":
        r"\bplaycosm\b",

    "PlenumHub":
        r"\bplenumhub\b",

    "Praxicon":
        r"\bpraxicon\b",

    "Xylomorphic computation":
        r"\bxylomorphic\b",

    "Admissibility":
        r"\badmissib\w*\b",

    "Reachability":
        r"\breachab\w*\b",

    "Continuation":
        r"\bcontinuation\b",

    "Provenance":
        r"\bprovenance\b",

    "Verification":
        r"\bverif\w*\b",

    "Persistence":
        r"\bpersist\w*\b",

    "Compression":
        r"\bcompress\w*\b",

    "Distinction":
        r"\bdistinction[s]?\b",

    "Repair":
        r"\brepair\w*\b",

    "Constraint closure":
        r"\bconstraint closure\b",

    "Structural compression":
        r"\bstructural compression\b",

    "Semantic geometry":
        r"\bsemantic geometr\w*\b",

    "Category theory":
        r"\bcategor(?:y|ical)\b",

    "Sheaf theory":
        r"\bshea(?:f|ves)\b",
}

results = []

for name, pattern in PROGRAMMES.items():

    matches = []

    for record in records:
        text = (
            record["title"] + "\n"
            + record["abstract"] + "\n"
            + record.get("title_clean", "") + "\n"
            + record.get("abstract_clean", "")
        )

        if re.search(pattern, text, re.I):
            matches.append({
                "id": record["id"],
                "title": record["title_clean"],
                "paths": record["paths"],
            })

    results.append({
        "programme": name,
        "count": len(matches),
        "records": matches,
    })

results.sort(
    key=lambda r: r["count"],
    reverse=True,
)

Path("metadata/programme-index.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2)
)

print("RESEARCH PROGRAMME AND TERMINOLOGY INDEX")
print("=" * 64)

for result in results:
    print(
        f'{result["count"]:5d}  '
        f'{result["programme"]}'
    )

print("\nCatalogue records:", len(records))
