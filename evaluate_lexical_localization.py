"""Evaluate lexical evidence localization against oracle spans."""

import json
import hashlib
import statistics
from pathlib import Path
from collections import defaultdict

import sklearn

from corpus_engine.epistemic.localization import (
    localize,
    span_overlap,
    VERSION,
)

SOURCE = Path(
    "benchmarks/proposition-conditioned-provenance-v1.json"
)

ORACLE = Path(
    "benchmarks/provenance-localization-v1.json"
)

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "lexical-localization-v1"
)

originals = {
    case["case_id"]: case
    for case in json.loads(
        SOURCE.read_text()
    )["cases"]
}

oracle_cases = [
    case
    for case in json.loads(
        ORACLE.read_text()
    )["cases"]
    if case["condition"] == "O2"
]

assert len(oracle_cases) == 40

identity = {
    "version": VERSION,
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "oracle_sha256": hashlib.sha256(
        ORACLE.read_bytes()
    ).hexdigest(),
    "implementation_sha256": hashlib.sha256(
        Path(
            "corpus_engine/epistemic/localization.py"
        ).read_bytes()
    ).hexdigest(),
    "runner_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "sklearn_version": sklearn.__version__,
    "max_sentences": 3,
    "methods": ["word", "character"],
}

run_id = hashlib.sha256(
    json.dumps(
        identity,
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()

ROOT = ROOT / run_id[:16]
ROOT.mkdir(parents=True, exist_ok=True)

records = []

for oracle in oracle_cases:

    original = originals[
        oracle["original_case_id"]
    ]

    text = original["passages"][0]["text"]

    proposition = original["claim"]["proposition"]

    reference = oracle["source_span"]

    assert text[
        reference["char_start"]:
        reference["char_end"]
    ] == oracle["passages"][0]["text"]

    for method in ("word", "character"):

        # Only the proposition and original evidence
        # are supplied to the localization algorithm.

        result = localize(
            proposition,
            text,
            method=method,
            max_sentences=3,
        )

        selected = result["selected"]

        agreement = (
            span_overlap(selected, reference)
            if selected is not None
            else {
                "exact": False,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "iou": 0.0,
                "contains_reference": False,
                "within_reference": False,
            }
        )

        oracle_rank = None
        best_candidate_f1 = 0.0

        for rank, candidate in enumerate(
            result["ranked"],
            start=1,
        ):

            overlap = span_overlap(
                candidate,
                reference,
            )

            best_candidate_f1 = max(
                best_candidate_f1,
                overlap["f1"],
            )

            if overlap["exact"]:

                oracle_rank = rank

        record = {
            "case_id": original["case_id"],
            "pair_id": original["pair_id"],
            "family": original["family"],
            "method": method,
            "claim": original["claim"],
            "original_passages": original["passages"],
            "expected_category": (
                original["expected_category"]
            ),
            "expected_properties": (
                original["expected_properties"]
            ),
            "oracle_span": reference,
            "oracle_text": oracle["passages"][0]["text"],
            "localization": result,
            "agreement": agreement,
            "oracle_rank": oracle_rank,
            "best_candidate_f1": best_candidate_f1,
            "source_characters": len(text),
            "retained_characters": (
                len(selected["text"])
                if selected else 0
            ),
        }

        records.append(record)

        print(
            f"{method:<10} "
            f"{original['case_id']:<36} "
            f"F1={agreement['f1']:.3f} "
            f"oracle_rank={oracle_rank} "
            f"{'EXACT' if agreement['exact'] else ''}"
        )


groups = defaultdict(list)

for record in records:

    method = record["method"]

    groups[method].append(record)

    groups[
        method + ":" + record["family"]
    ].append(record)

summary = {}

print("\nLEXICAL LOCALIZATION SUMMARY")

for group, subset in sorted(groups.items()):

    n = len(subset)

    exact = sum(
        r["agreement"]["exact"]
        for r in subset
    )

    coverage = sum(
        r["oracle_rank"] is not None
        for r in subset
    )

    top3 = sum(
        r["oracle_rank"] is not None
        and r["oracle_rank"] <= 3
        for r in subset
    )

    source_characters = sum(
        r["source_characters"]
        for r in subset
    )

    retained_characters = sum(
        r["retained_characters"]
        for r in subset
    )

    s = {
        "cases": n,
        "exact": exact,
        "exact_accuracy": exact / n,
        "oracle_candidate_coverage": coverage,
        "oracle_top3": top3,
        "mean_reciprocal_rank": statistics.mean(
            1 / r["oracle_rank"]
            if r["oracle_rank"] is not None
            else 0.0
            for r in subset
        ),
        "mean_precision": statistics.mean(
            r["agreement"]["precision"]
            for r in subset
        ),
        "mean_recall": statistics.mean(
            r["agreement"]["recall"]
            for r in subset
        ),
        "mean_f1": statistics.mean(
            r["agreement"]["f1"]
            for r in subset
        ),
        "mean_best_candidate_f1": statistics.mean(
            r["best_candidate_f1"]
            for r in subset
        ),
        "contains_reference": sum(
            r["agreement"]["contains_reference"]
            for r in subset
        ),
        "within_reference": sum(
            r["agreement"]["within_reference"]
            for r in subset
        ),
        "character_retention": (
            retained_characters / source_characters
        ),
    }

    summary[group] = s

    print(
        f"{group:<38} "
        f"exact={exact}/{n} "
        f"coverage={coverage}/{n} "
        f"top3={top3}/{n} "
        f"F1={s['mean_f1']:.4f} "
        f"retained={s['character_retention']:.2%}"
    )

print("\nLOCALIZATION ERROR EXAMPLES")

for method in ("word", "character"):

    failures = [
        r for r in records
        if r["method"] == method
        and not r["agreement"]["exact"]
    ]

    failures.sort(
        key=lambda r: r["agreement"]["f1"]
    )

    for record in failures[:3]:

        selected = record["localization"]["selected"]

        print("\nMETHOD:", method)
        print("CASE:", record["case_id"])
        print("TARGET:", record["claim"]["proposition"])
        print("ORACLE:", record["oracle_text"])
        print(
            "SELECTED:",
            selected["text"] if selected else None,
        )
        print("AGREEMENT:", record["agreement"])

for filename, value in (
    ("run-manifest.json", identity),
    ("results.json", records),
    ("summary.json", summary),
):

    (ROOT / filename).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", ROOT)
