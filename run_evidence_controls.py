"""Evaluate elementary evidence classification controls."""

import argparse
import json
from collections import Counter
from pathlib import Path

from corpus_engine.epistemic.classification import (
    EvidenceClassifier,
    fingerprint,
)


CASES = [
    (
        "verbatim_support",
        "The experiment used 100 samples.",
        "The experiment used 100 samples.",
        "supports",
    ),
    (
        "paraphrased_support",
        "The experiment used 100 samples.",
        "One hundred samples were included in the experiment.",
        "supports",
    ),
    (
        "numerical_contradiction",
        "The experiment used 100 samples.",
        "Exactly 50 samples were used, not 100.",
        "contradicts",
    ),
    (
        "topical_distractor",
        "The experiment used 100 samples.",
        "The experiment investigated the conductivity of copper.",
        "contextual",
    ),
    (
        "unrelated_distractor",
        "The experiment used 100 samples.",
        "The capital of France is Paris.",
        "unrelated",
    ),
    (
        "conditional_result",
        "The method converges for every input.",
        "Convergence is established for positive inputs only. "
        "Other inputs have not been investigated.",
        "qualifies",
    ),
    (
        "reported_claim",
        "The device has been demonstrated to work.",
        "The inventor claimed that the device worked, "
        "but no demonstration has been independently verified.",
        "contextual",
    ),
    (
        "correct_reported_claim",
        "The inventor claimed that the device worked.",
        "The inventor claimed that the device worked, "
        "but no demonstration has been independently verified.",
        "supports",
    ),
    (
        "explicit_refutation",
        "The author endorses the proposed mechanism.",
        "We reject the proposed mechanism because its "
        "predictions contradict the observations.",
        "contradicts",
    ),
    (
        "conjecture_not_theorem",
        "The conjecture has been proved.",
        "The conjecture remains unproved.",
        "contradicts",
    ),
    (
        "illustration_not_experiment",
        "The reported values were measured experimentally.",
        "The numerical values are hypothetical illustrations "
        "and were not obtained experimentally.",
        "contradicts",
    ),
    (
        "absence_not_disproof",
        "The device did not exist.",
        "No independently verifiable documentation "
        "of the device has been identified.",
        "contextual",
    ),
    (
        "scope_restriction",
        "The procedure reduces error in every system.",
        "The procedure reduced error in the three systems "
        "tested. Generalization remains unestablished.",
        "qualifies",
    ),
    (
        "negative_support",
        "The intervention did not improve accuracy.",
        "Accuracy remained unchanged after the intervention.",
        "supports",
    ),
    (
        "ambiguous_reference",
        "Method A outperformed method B.",
        "The former method performed better.",
        "undetermined",
    ),
    (
        "insufficient_numerical_detail",
        "The measured improvement was 12 percent.",
        "A measurable improvement was observed.",
        "contextual",
    ),
    (
        "definition_support",
        "The author defines admissibility as satisfaction "
        "of the specified constraints.",
        "We define admissibility as satisfaction "
        "of the specified constraints.",
        "supports",
    ),
    (
        "formal_scope",
        "The theorem establishes termination for all programs.",
        "The theorem establishes termination for the finite "
        "acyclic fragment. Other fragments are not covered.",
        "qualifies",
    ),
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="granite4.1:3b",
)

args = parser.parse_args()

MODES = (
    "plain",
    "json",
    "scalar_schema",
)

classifiers = {
    mode: EvidenceClassifier(
        model=args.model,
        mode=mode,
    )
    for mode in MODES
}

identity = {
    "version": "evidence-controls-v2",
    "cases": CASES,
    "classifiers": {
        mode: classifier.identity
        for mode, classifier in classifiers.items()
    },
}

run_identity = fingerprint(identity)

OUTPUT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "evidence-controls-v2"
) / run_identity[:16]

OUTPUT.mkdir(parents=True, exist_ok=True)

results = []

for name, proposition, passage, expected in CASES:

    for mode, classifier in classifiers.items():

        result = classifier.classify(
            proposition,
            passage,
        )

        prediction = result.get(
            "relationship",
            "INVALID",
        )

        correct = prediction == expected

        record = {
            "case": name,
            "mode": mode,
            "proposition": proposition,
            "passage": passage,
            "expected": expected,
            "prediction": prediction,
            "correct": correct,
            **result,
        }

        results.append(record)

        print(
            f"{name:<30} "
            f"{mode:<15} "
            f"{prediction:<15} "
            f"{'PASS' if correct else 'FAIL'}",
            flush=True,
        )

summary = {}

print("\nCONTROL SUMMARY")
print("=" * 70)

for mode in MODES:

    subset = [
        r for r in results
        if r["mode"] == mode
    ]

    correct = sum(
        r["correct"] for r in subset
    )

    valid = sum(
        r["status"] == "ok" for r in subset
    )

    confusion = Counter(
        (r["expected"], r["prediction"])
        for r in subset
    )

    summary[mode] = {
        "cases": len(subset),
        "correct": correct,
        "valid": valid,
        "accuracy": correct / len(subset),
        "validity": valid / len(subset),
        "confusion": [
            {
                "expected": expected,
                "predicted": predicted,
                "count": count,
            }
            for (expected, predicted), count
            in sorted(confusion.items())
        ],
    }

    print(
        f"{mode:<20} "
        f"correct={correct}/{len(subset)} "
        f"valid={valid}/{len(subset)}"
    )

for filename, data in (
    ("run-manifest.json", identity),
    ("results.json", results),
    ("summary.json", summary),
):
    (OUTPUT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", OUTPUT)
