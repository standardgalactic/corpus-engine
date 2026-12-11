"""Prepare evidence bundles for epistemic warrant adjudication."""

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2/"
    "pairwise-evidence-pilot-v1/0d34bb8bb9d46475"
)

OUTPUT = ROOT / "warrant-adjudication-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / "pairwise-results.json"

records = json.loads(SOURCE.read_text())

groups = defaultdict(list)

for record in records:
    groups[record["claim_id"]].append(record)

EVIDENTIAL = {
    "supports",
    "qualifies",
    "contradicts",
}

bundles = []

for claim_id, subset in sorted(groups.items()):

    first = subset[0]

    assert all(
        r["original_claim"] == first["original_claim"]
        for r in subset
    )

    valid = [
        r for r in subset
        if r["status"] == "ok"
    ]

    passages = []

    for record in valid:

        passages.append({
            "passage_id": record["passage_id"],
            "text": record["passage_text"],
            "source_class": record["source_class"],
            "section": record["section"],
            "retrieval_score": record["retrieval_score"],
            "elementary_relationship": record["relationship"],
            "original_relationship": record[
                "original_relationship"
            ],
            "revised_relationship": record[
                "revised_relationship"
            ],
        })

    evidential = [
        p for p in passages
        if p["elementary_relationship"] in EVIDENTIAL
    ]

    primary = [
        p for p in evidential
        if p["source_class"] == "authorial"
    ]

    derived = [
        p for p in evidential
        if p["source_class"] == "generated"
    ]

    bundle = {
        "claim_id": claim_id,
        "document_id": first["document_id"],
        "stage": first["stage"],
        "arm": first["arm"],
        "transition": first["transition"],
        "original_claim": first["original_claim"],
        "candidate_count": len(subset),
        "classified_count": len(valid),
        "classification_complete": (
            len(valid) == len(subset)
        ),
        "all_candidates": passages,
        "authorial_evidence": primary,
        "derived_evidence": derived,
        "authorial_evidence_available": bool(primary),
        "derived_evidence_available": bool(derived),
        "adjudication_status": "pending",
    }

    bundles.append(bundle)

summary = {
    "claims": len(bundles),
    "candidate_pairs": len(records),
    "complete_claims": sum(
        b["classification_complete"]
        for b in bundles
    ),
    "claims_with_authorial_evidence": sum(
        b["authorial_evidence_available"]
        for b in bundles
    ),
    "claims_with_derived_evidence": sum(
        b["derived_evidence_available"]
        for b in bundles
    ),
    "claims_with_only_derived_evidence": sum(
        b["derived_evidence_available"]
        and not b["authorial_evidence_available"]
        for b in bundles
    ),
    "claims_without_evidential_selection": sum(
        not b["authorial_evidence_available"]
        and not b["derived_evidence_available"]
        for b in bundles
    ),
    "authorial_relationships": dict(Counter(
        p["elementary_relationship"]
        for b in bundles
        for p in b["authorial_evidence"]
    )),
    "derived_relationships": dict(Counter(
        p["elementary_relationship"]
        for b in bundles
        for p in b["derived_evidence"]
    )),
}

manifest = {
    "version": "warrant-adjudication-preparation-v1",
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "new_inference_requests": 0,
    "semantic_verification_performed": False,
}

for filename, data in (
    ("evidence-bundles.json", bundles),
    ("preparation-summary.json", summary),
    ("preparation-manifest.json", manifest),
):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )

print(json.dumps(summary, indent=2))
print("\nOutput:", OUTPUT)
