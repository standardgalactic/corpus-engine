"""Recover valid passage selections from inconsistent responses."""

import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2"
)

RUN = ROOT / "attribution" / "cd72b92eb61f905b"
OUTPUT = RUN / "recovered-v1"

OUTPUT.mkdir(parents=True, exist_ok=True)

STAGES = ("P0", "P1", "P2", "P3", "P4", "P5")

RELATIONSHIPS = {
    "supports",
    "qualifies",
    "contradicts",
    "contextual",
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(path)


registry_path = ROOT / "passage-registry.json"
results_path = RUN / "attribution-results.json"

registry = {
    p["passage_id"]: p
    for p in read_json(registry_path)
}

original = read_json(results_path)

recovered = []
failures = []

for record in original:
    try:
        raw = json.loads(record["raw_response"])

        assert isinstance(raw, dict)

        selections = raw["attributions"]
        assert isinstance(selections, list)

        candidates = {
            f"P{i + 1:02d}": candidate
            for i, candidate in enumerate(
                record["candidate_passages"]
            )
        }

        seen = set()
        attributions = []

        for selection in selections:
            label = selection["passage"]
            relation = selection["relationship"]

            assert label in candidates
            assert label not in seen
            assert relation in RELATIONSHIPS

            seen.add(label)

            candidate = candidates[label]

            passage_id = candidate["passage_id"]
            passage = registry[passage_id]

            assert (
                passage["document_id"]
                == record["document_id"]
            )

            assert (
                STAGES.index(
                    passage["first_disclosure_stage"]
                )
                <= STAGES.index(record["stage"])
            )

            attributions.append({
                "passage_id": passage_id,
                "original_label": label,
                "relationship": relation,
                "source_class": passage["source_class"],
                "section": passage["section"],
                "retrieval_score": candidate[
                    "retrieval_score"
                ],
                "verification_status": "unverified",
            })

        original_status = raw.get("assessment")

        derived_status = (
            "passages_selected"
            if attributions
            else "no_passages_selected"
        )

        consistent = (
            bool(attributions)
            == (original_status == "evidence_selected")
        )

        recovered.append({
            **record,
            "original_validation_status": record["status"],
            "original_model_assessment": original_status,
            "derived_selection_status": derived_status,
            "original_status_consistent": consistent,
            "recovery_status": "ok",
            "attributions": attributions,
        })

    except Exception as exc:
        failures.append({
            "claim_id": record["claim_id"],
            "error": repr(exc),
        })


groups = defaultdict(list)

for record in recovered:
    groups[
        record["stage"],
        record["arm"]
    ].append(record)


def summarize(records):
    relationships = Counter(
        a["relationship"]
        for r in records
        for a in r["attributions"]
    )

    def has_relation(record, relation, source=None):
        return any(
            a["relationship"] == relation
            and (
                source is None
                or a["source_class"] == source
            )
            for a in record["attributions"]
        )

    return {
        "claims": len(records),
        "nonempty_selections": sum(
            bool(r["attributions"])
            for r in records
        ),
        "empty_selections": sum(
            not r["attributions"]
            for r in records
        ),
        "authorial_support_selected": sum(
            has_relation(r, "supports", "authorial")
            for r in records
        ),
        "generated_support_selected": sum(
            has_relation(r, "supports", "generated")
            for r in records
        ),
        "qualifications_selected": sum(
            has_relation(r, "qualifies")
            for r in records
        ),
        "contradictions_selected": sum(
            has_relation(r, "contradicts")
            for r in records
        ),
        "total_attributions": sum(
            len(r["attributions"])
            for r in records
        ),
        "inconsistent_original_status": sum(
            not r["original_status_consistent"]
            for r in records
        ),
        "relationships": dict(relationships),
    }


summary = {
    "original_records": len(original),
    "recovered_records": len(recovered),
    "recovery_failures": len(failures),
    "overall": summarize(recovered),
    "by_stage": {},
}

print("\nRECOVERED ATTRIBUTIONS")
print("=" * 90)

print(
    f"{'Stage':<7}"
    f"{'Arm':<14}"
    f"{'Claims':>8}"
    f"{'Selected':>10}"
    f"{'Primary':>10}"
    f"{'Derived':>10}"
    f"{'Empty':>8}"
)

for (stage, arm), records in sorted(groups.items()):
    result = summarize(records)

    summary["by_stage"].setdefault(
        stage, {}
    )[arm] = result

    print(
        f"{stage:<7}"
        f"{arm:<14}"
        f"{result['claims']:>8}"
        f"{result['nonempty_selections']:>10}"
        f"{result['authorial_support_selected']:>10}"
        f"{result['generated_support_selected']:>10}"
        f"{result['empty_selections']:>8}"
    )

manifest = {
    "version": "attribution-recovery-v1",
    "source_results_sha256": hashlib.sha256(
        results_path.read_bytes()
    ).hexdigest(),
    "source_registry_sha256": hashlib.sha256(
        registry_path.read_bytes()
    ).hexdigest(),
    "new_inference_requests": 0,
    "semantic_verification_performed": False,
}

write_json(
    OUTPUT / "recovered-attributions.json",
    recovered,
)

write_json(
    OUTPUT / "recovery-summary.json",
    summary,
)

write_json(
    OUTPUT / "recovery-failures.json",
    failures,
)

write_json(
    OUTPUT / "recovery-manifest.json",
    manifest,
)

print("\nOVERALL")
print(json.dumps(summary["overall"], indent=2))

print("\nRecovery failures:", len(failures))
print("Output:", OUTPUT)
