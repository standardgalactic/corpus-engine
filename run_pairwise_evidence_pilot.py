"""Compare elementary classification with joint attribution."""

import argparse
import json
import random
from pathlib import Path
from collections import Counter, defaultdict

from corpus_engine.epistemic.classification import (
    EvidenceClassifier,
    fingerprint,
)


ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/epistemic-pilot-v2"
)

ATTRIBUTION = ROOT / "attribution"

OLD = ATTRIBUTION / "cd72b92eb61f905b"
NEW = ATTRIBUTION / "c3caf7e57d47eaef"

COMPARISON = (
    ATTRIBUTION / "schema-comparison-v1"
)

SEED = 42

TRANSITIONS = (
    "selection_withdrawn",
    "selected_in_both",
    "empty_in_both",
)


def load(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="granite4.1:3b",
)

parser.add_argument(
    "--mode",
    choices=[
        "plain",
        "json",
        "scalar_schema",
    ],
    default="scalar_schema",
)

parser.add_argument(
    "--per-group",
    type=int,
    default=20,
)

args = parser.parse_args()

assert args.per_group > 0

registry = {
    p["passage_id"]: p
    for p in load(ROOT / "passage-registry.json")
}

original = {
    r["claim_id"]: r
    for r in load(
        OLD / "attribution-results.json"
    )
}

revised = {
    r["claim_id"]: r
    for r in load(
        NEW / "attribution-results.json"
    )
}

comparisons = load(
    COMPARISON / "claim-comparisons.json"
)

assert set(original) == set(revised)

assert set(original) == {
    r["claim_id"] for r in comparisons
}


# Sample each transition population across
# its available disclosure stages.

rng = random.Random(SEED)

sample = []

for transition in TRANSITIONS:

    by_stage = defaultdict(list)

    for record in comparisons:
        if record["transition"] == transition:
            by_stage[record["stage"]].append(record)

    for records in by_stage.values():
        records.sort(
            key=lambda r: r["claim_id"]
        )

        rng.shuffle(records)

    selected = []

    while len(selected) < args.per_group:

        progress = False

        for stage in sorted(by_stage):

            if by_stage[stage]:

                selected.append(
                    by_stage[stage].pop()
                )

                progress = True

            if len(selected) == args.per_group:
                break

        if not progress:
            break

    sample.extend(selected)


classifier = EvidenceClassifier(
    model=args.model,
    mode=args.mode,
    seed=SEED,
)

identity = {
    "version": "pairwise-evidence-pilot-v1",
    "classifier": classifier.identity,
    "seed": SEED,
    "per_group": args.per_group,
    "registry_sha256": fingerprint(registry),
    "original_sha256": fingerprint(original),
    "revised_sha256": fingerprint(revised),
    "sample_ids": [
        r["claim_id"] for r in sample
    ],
}

run_identity = fingerprint(identity)

OUTPUT = (
    ROOT / "pairwise-evidence-pilot-v1"
    / run_identity[:16]
)

write_json(
    OUTPUT / "run-manifest.json",
    {
        **identity,
        "run_identity": run_identity,
    },
)

write_json(
    OUTPUT / "sample.json",
    sample,
)


# Classify every candidate, including candidates
# rejected by both original attribution systems.

total = sum(
    len(
        original[r["claim_id"]][
            "candidate_passages"
        ]
    )
    for r in sample
)

print("Sampled claims:", len(sample))
print("Candidate pairs:", total)

results = []

for claim in sample:

    claim_id = claim["claim_id"]

    source = original[claim_id]

    proposition = source[
        "original_claim"
    ]["proposition"]

    assert (
        source["candidate_passages"]
        == revised[claim_id]["candidate_passages"]
    )

    for candidate in source["candidate_passages"]:

        passage_id = candidate["passage_id"]
        passage = registry[passage_id]

        assert (
            passage["document_id"]
            == source["document_id"]
        )

        assert (
            int(passage["first_disclosure_stage"][1:])
            <= int(source["stage"][1:])
        )

        pair_id = fingerprint({
            "claim_id": claim_id,
            "passage_id": passage_id,
        })

        checkpoint = (
            OUTPUT / "completed"
            / f"{pair_id}.json"
        )

        if checkpoint.exists():

            record = load(checkpoint)

            assert (
                record["run_identity"]
                == run_identity
            )

            assert record["pair_id"] == pair_id

        else:

            try:
                result = classifier.classify(
                    proposition,
                    passage["text"],
                )

            except Exception as exc:
                result = {
                    "status": "request_failed",
                    "error": repr(exc),
                }

            record = {
                "run_identity": run_identity,
                "pair_id": pair_id,
                "claim_id": claim_id,
                "document_id": source["document_id"],
                "stage": source["stage"],
                "arm": source["arm"],
                "transition": claim["transition"],
                "proposition": proposition,
                "original_claim": source["original_claim"],
                "passage_id": passage_id,
                "passage_text": passage["text"],
                "source_class": passage["source_class"],
                "section": passage["section"],
                "retrieval_score": candidate[
                    "retrieval_score"
                ],
                "original_relationship": claim[
                    "original_selections"
                ].get(passage_id),
                "revised_relationship": claim[
                    "revised_selections"
                ].get(passage_id),
                **result,
            }

            write_json(
                checkpoint,
                record,
            )

        results.append(record)

        print(
            f"{len(results):>4}/{total} | "
            f"{record['transition']:<22} | "
            f"{record['stage']} | "
            f"{record.get('relationship', record['status'])}",
            flush=True,
        )


def summarize(records):

    valid = [
        r for r in records
        if r["status"] == "ok"
    ]

    originally_selected = [
        r for r in valid
        if r["original_relationship"] is not None
    ]

    subsequently_selected = [
        r for r in valid
        if r["revised_relationship"] is not None
    ]

    withdrawn = [
        r for r in valid
        if (
            r["original_relationship"] is not None
            and r["revised_relationship"] is None
        )
    ]

    never_selected = [
        r for r in valid
        if (
            r["original_relationship"] is None
            and r["revised_relationship"] is None
        )
    ]

    def agreement(subset, field):

        if not subset:
            return None

        return sum(
            r["relationship"] == r[field]
            for r in subset
        ) / len(subset)

    def labels(subset):
        return dict(Counter(
            r["relationship"] for r in subset
        ))

    return {
        "pairs": len(records),
        "valid": len(valid),
        "statuses": dict(Counter(
            r["status"] for r in records
        )),
        "relationships": labels(valid),
        "originally_selected_pairs": len(
            originally_selected
        ),
        "revised_selected_pairs": len(
            subsequently_selected
        ),
        "original_relationship_agreement": agreement(
            originally_selected,
            "original_relationship",
        ),
        "revised_relationship_agreement": agreement(
            subsequently_selected,
            "revised_relationship",
        ),
        "withdrawn_pairs": len(withdrawn),
        "withdrawn_relationships": labels(withdrawn),
        "never_selected_pairs": len(never_selected),
        "never_selected_relationships": labels(
            never_selected
        ),
        "authorial_support_pairs": sum(
            r["relationship"] == "supports"
            and r["source_class"] == "authorial"
            for r in valid
        ),
        "generated_support_pairs": sum(
            r["relationship"] == "supports"
            and r["source_class"] == "generated"
            for r in valid
        ),
    }


groups = defaultdict(list)

for record in results:
    groups[record["transition"]].append(record)

summary = {
    "sampled_claims": len(sample),
    "overall": summarize(results),
    "by_transition": {
        transition: summarize(records)
        for transition, records
        in sorted(groups.items())
    },
}

write_json(
    OUTPUT / "pairwise-results.json",
    results,
)

write_json(
    OUTPUT / "pairwise-summary.json",
    summary,
)

print("\nPAIRWISE SUMMARY")
print(json.dumps(summary, indent=2))
print("\nOutput:", OUTPUT)
