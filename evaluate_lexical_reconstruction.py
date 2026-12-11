"""Evaluate epistemic sufficiency of lexical localization."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from collections import Counter, defaultdict

from corpus_engine.epistemic.factorized import (
    FactorizedReconstructor,
    PROPERTIES,
    derive_category,
)

from corpus_engine.epistemic.classification import (
    fingerprint,
)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="granite4.1:8b")
args = parser.parse_args()

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

LEXICAL = (
    BASE
    / "lexical-localization-v1"
    / "73375d848caa78e6"
    / "results.json"
)

cases = json.loads(LEXICAL.read_text())

assert len(cases) == 80

engine = FactorizedReconstructor(model=args.model)


def matching_run(directory):

    matches = []

    for path in sorted(
        (BASE / directory).glob("*/full/results.json")
    ):

        manifest = json.loads(
            (path.parent.parent / "run-manifest.json")
            .read_text()
        )

        if manifest["engine"] == engine.identity:
            matches.append(path)

    assert len(matches) == 1, (
        directory, matches
    )

    return matches[0]


original_path = matching_run(
    "provenance-benchmark-v1"
)

oracle_path = matching_run(
    "localization-controls-v1"
)

original_records = json.loads(
    original_path.read_text()
)

oracle_records = json.loads(
    oracle_path.read_text()
)

originals = {
    r["case_id"]: r
    for r in original_records
}

oracles = {
    r["original_case_id"]: r
    for r in oracle_records
    if r["condition"] == "O2"
}

identity = {
    "version": "lexical-reconstruction-v1",
    "engine": engine.identity,
    "runner_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "inputs": {
        str(path): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in (
            LEXICAL,
            original_path,
            oracle_path,
        )
    },
}

run_identity = fingerprint(identity)

ROOT = (
    BASE
    / "lexical-reconstruction-v1"
    / run_identity[:16]
)


def write_json(path, value):

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as handle:

        json.dump(
            value,
            handle,
            indent=2,
            ensure_ascii=False,
        )

        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    temporary.replace(path)


write_json(ROOT / "run-manifest.json", identity)


def evidence_key(claim, passages):

    return fingerprint({
        "claim": claim,
        "passages": passages,
    })


# Index previously evaluated evidence representations.
# Only valid complete responses are reusable.

cache = {}

for origin, records in (
    ("O1", original_records),
    ("oracle-control", oracle_records),
):

    for record in records:

        responses = record["property_results"]

        if not all(
            responses[name]["status"] == "ok"
            for name in PROPERTIES
        ):
            continue

        key = evidence_key(
            record["claim"],
            record["passages"],
        )

        cache.setdefault(key, {
            "origin": origin,
            "case_id": record["case_id"],
            "responses": responses,
        })


results = []
cost = Counter()
start = time.monotonic()

for case in cases:

    case_id = case["case_id"]
    method = case["method"]

    original = originals[case_id]
    oracle = oracles[case_id]

    selected = case["localization"]["selected"]

    checkpoint = (
        ROOT
        / "completed"
        / f"{case_id}-{method}.json"
    )

    if checkpoint.exists():

        record = json.loads(
            checkpoint.read_text()
        )

        assert record["run_identity"] == run_identity
        assert record["case_id"] == case_id
        assert record["method"] == method

        results.append(record)
        cost["checkpoint_hits"] += 1
        continue

    if selected is None:

        passages = []
        responses = {}
        origin = "no_evidence"

    else:

        source = original["passages"][0]["text"]

        assert source[
            selected["char_start"]:
            selected["char_end"]
        ] == selected["text"]

        passages = [{
            **original["passages"][0],
            "text": selected["text"],
        }]

        key = evidence_key(
            case["claim"],
            passages,
        )

        if key in cache:

            cached = cache[key]

            responses = cached["responses"]
            origin = cached["origin"]

            cost["reused_property_responses"] += 4

        else:

            responses = {}

            for name in PROPERTIES:

                property_path = (
                    ROOT
                    / "properties"
                    / key
                    / f"{name}.json"
                )

                if property_path.exists():

                    response = json.loads(
                        property_path.read_text()
                    )

                    cost["property_checkpoint_hits"] += 1

                else:

                    response = engine.classify_property(
                        case["claim"],
                        passages,
                        name,
                    )

                    write_json(
                        property_path,
                        response,
                    )

                    cost["new_property_requests"] += 1

                    cost["new_inference_seconds"] += (
                        response.get("elapsed_seconds")
                        or 0
                    )

                    cost["new_prompt_tokens"] += (
                        response.get("prompt_eval_count")
                        or 0
                    )

                    cost["new_generated_tokens"] += (
                        response.get("eval_count")
                        or 0
                    )

                responses[name] = response

            origin = "new_localization"

            if all(
                r["status"] == "ok"
                for r in responses.values()
            ):

                cache[key] = {
                    "origin": "same_run",
                    "case_id": case_id,
                    "responses": responses,
                }

    properties = {
        name: (
            responses[name].get("value")
            if name in responses
            and responses[name]["status"] == "ok"
            else None
        )
        for name in PROPERTIES
    }

    complete = all(
        value is not None
        for value in properties.values()
    )

    predicted = (
        derive_category(properties)
        if complete
        else None
    )

    property_correct = {
        name: (
            properties[name]
            == case["expected_properties"][name]
        )
        for name in PROPERTIES
    }

    category_correct = (
        complete
        and predicted == case["expected_category"]
    )

    agreement = case["agreement"]

    if selected is None:
        relation = "no_selection"
    elif agreement["exact"]:
        relation = "exact"
    elif agreement["within_reference"]:
        relation = "strict_subset"
    elif agreement["contains_reference"]:
        relation = "strict_superset"
    elif agreement["f1"] > 0:
        relation = "partial_overlap"
    else:
        relation = "disjoint"

    record = {
        "run_identity": run_identity,
        "case_id": case_id,
        "pair_id": case["pair_id"],
        "family": case["family"],
        "method": method,
        "claim": case["claim"],
        "passages": passages,
        "localization_relation": relation,
        "agreement": agreement,
        "source_characters": case["source_characters"],
        "retained_characters": case["retained_characters"],
        "inference_origin": origin,
        "property_results": responses,
        "properties": properties,
        "property_correct": property_correct,
        "complete": complete,
        "predicted_category": predicted,
        "expected_category": case["expected_category"],
        "expected_properties": case["expected_properties"],
        "category_correct": category_correct,
        "exact_properties": all(
            property_correct.values()
        ),
        "original_correct": original["category_correct"],
        "oracle_correct": oracle["category_correct"],
    }

    write_json(checkpoint, record)

    results.append(record)

    print(
        f"{len(results):>3}/{len(cases)} "
        f"{method:<10} "
        f"{case_id:<34} "
        f"{relation:<16} "
        f"{str(predicted):<24} "
        f"{'PASS' if category_correct else 'FAIL'} "
        f"[{origin}]",
        flush=True,
    )


groups = defaultdict(list)

for record in results:

    method = record["method"]

    groups[method].append(record)

    groups[
        method + ":" + record["family"]
    ].append(record)

    groups[
        method + ":" + record["localization_relation"]
    ].append(record)

summary = {}

print("\nLEXICAL RECONSTRUCTION SUMMARY")

for group, records in sorted(groups.items()):

    n = len(records)

    old = sum(
        r["original_correct"] for r in records
    )

    new = sum(
        r["category_correct"] for r in records
    )

    exact = sum(
        r["exact_properties"] for r in records
    )

    elementary = sum(
        sum(r["property_correct"].values())
        for r in records
    )

    corrected = sum(
        not r["original_correct"]
        and r["category_correct"]
        for r in records
    )

    regressed = sum(
        r["original_correct"]
        and not r["category_correct"]
        for r in records
    )

    s = {
        "cases": n,
        "original_correct": old,
        "localized_correct": new,
        "oracle_correct": sum(
            r["oracle_correct"] for r in records
        ),
        "exact_properties": exact,
        "elementary_correct": elementary,
        "elementary_total": n * 4,
        "corrected": corrected,
        "regressed": regressed,
        "character_retention": (
            sum(
                r["retained_characters"]
                for r in records
            )
            / sum(
                r["source_characters"]
                for r in records
            )
        ),
    }

    summary[group] = s

    print(
        f"{group:<42} "
        f"{old}/{n} -> {new}/{n} "
        f"exact={exact}/{n} "
        f"properties={elementary}/{4*n} "
        f"corrected={corrected} "
        f"regressed={regressed}"
    )


print("\nPAIRED DISCRIMINATION")

pair_summary = {}

for method in ("word", "character"):

    pairs = defaultdict(list)

    for record in results:

        if record["method"] == method:

            pairs[record["pair_id"]].append(record)

    assert len(pairs) == 20
    assert all(len(p) == 2 for p in pairs.values())

    both_correct = sum(
        all(r["category_correct"] for r in pair)
        for pair in pairs.values()
    )

    both_exact = sum(
        all(r["exact_properties"] for r in pair)
        for pair in pairs.values()
    )

    pair_summary[method] = {
        "pairs": len(pairs),
        "both_categories_correct": both_correct,
        "both_property_vectors_correct": both_exact,
    }

    print(
        f"{method:<12} "
        f"category={both_correct}/{len(pairs)} "
        f"exact={both_exact}/{len(pairs)}"
    )


cost["invocation_seconds"] = (
    time.monotonic() - start
)

print("\nCOST")
print(json.dumps(dict(cost), indent=2))

for filename, value in (
    ("results.json", results),
    ("summary.json", summary),
    ("pair-summary.json", pair_summary),
    ("cost.json", dict(cost)),
):

    write_json(ROOT / "full" / filename, value)

print("\nOutput:", ROOT)
