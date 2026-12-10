#!/usr/bin/env python3

import hashlib
import json

from pathlib import Path


ROOT = (
    Path(__file__).resolve().parent
    / "experiments"
    / "representational-sufficiency"
)

SOURCE = (
    ROOT
    / "inventory-v2"
    / "family-consolidation-decisions.json"
)

OUTPUT = ROOT / "family-decision-ledger.json"


from relationship_identity import relationship_key


if OUTPUT.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing ledger: {OUTPUT}"
    )


historical = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

decisions = {}

for pair in historical:

    a, b = sorted([
        pair["family_a"],
        pair["family_b"],
    ])

    key = relationship_key(a, b)

    if key in decisions:
        raise ValueError(
            f"Duplicate historical relationship: {key}"
        )

    decisions[key] = {
        "relationship_id": key,
        "family_a": a,
        "family_b": b,
        "decision": pair["decision"],
        "decision_status": pair["decision_status"],
        "manuscript_identity_verified": False,
        "rationale": pair["rationale"],
        "origin": "inventory-v2",
        "historical_evidence": pair,
    }


ledger = {
    "ledger_version": "1.0",
    "scope": "provisional leakage prevention",
    "source_artifact": str(
        SOURCE.relative_to(ROOT)
    ),
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "decisions": decisions,
}


temporary = OUTPUT.with_suffix(".json.tmp")

temporary.write_text(
    json.dumps(
        ledger,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

temporary.replace(OUTPUT)

print(f"Migrated {len(decisions)} historical decisions.")
print(OUTPUT)
