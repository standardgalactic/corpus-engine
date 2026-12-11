#!/usr/bin/env python3

import re
from pathlib import Path

FILES = [
    "audit_manuscript_families.py",
    "detect_manuscript_relationships.py",
    "consolidate_manuscript_families.py",
    "audit_extraction_fidelity.py",
    "inspect_extraction_anomalies.py",
]

PATTERNS = [
    r'^ROOT = \(\n'
    r'    Path\(__file__\)\.resolve\(\)\.parent\n'
    r'    / "experiments"\n'
    r'    / "representational-sufficiency"\n'
    r'    / "inventory-v2"\n'
    r'\)',

    r'^ROOT = \(\n'
    r'    ENGINE\n'
    r'    / "experiments"\n'
    r'    / "representational-sufficiency"\n'
    r'    / "inventory-v2"\n'
    r'\)',

    r'^ROOT = Path\(\n'
    r'    "experiments/representational-sufficiency/inventory-v2"\n'
    r'\)',
]

REPLACEMENT = (
    "from corpus_configuration import inventory_directory\n\n"
    "ROOT = inventory_directory()"
)

planned = {}

for filename in FILES:

    path = Path(filename)
    source = path.read_text(encoding="utf-8")

    matches = [
        pattern
        for pattern in PATTERNS
        if re.search(pattern, source, re.MULTILINE)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{filename}: expected exactly one matching path definition"
        )

    updated, count = re.subn(
        matches[0],
        REPLACEMENT,
        source,
        flags=re.MULTILINE,
    )

    if count != 1:
        raise RuntimeError(
            f"{filename}: unexpected replacement count {count}"
        )

    compile(updated, filename, "exec")

    planned[path] = updated

for path, updated in planned.items():

    path.write_text(updated, encoding="utf-8")

    print(f"Updated {path}")

print(f"\nSuccessfully parameterized {len(planned)} scripts.")
