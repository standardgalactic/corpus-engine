"""Diagnostic controls for epistemic warrant adjudication."""

import argparse
import json
from pathlib import Path
from collections import Counter

from corpus_engine.epistemic.adjudication import (
    WarrantAdjudicator,
    fingerprint,
)

# Each case contains:
# identifier, dimension, proposition, stance,
# epistemic status, passage, expected judgement.

CASES = [
    (
        "content_exact",
        "content",
        "The experiment used 100 samples.",
        "endorses",
        "empirical_result",
        "The experiment used exactly 100 samples.",
        "supported",
    ),
    (
        "content_scope",
        "content",
        "The algorithm terminates for all programs.",
        "endorses",
        "formal_result",
        "Termination is established only for the "
        "finite acyclic fragment.",
        "overgeneralized",
    ),
    (
        "content_partial",
        "content",
        "The method improves accuracy and reduces memory.",
        "endorses",
        "empirical_result",
        "The method improves accuracy. Memory usage "
        "was not measured.",
        "partially_supported",
    ),
    (
        "content_contradiction",
        "content",
        "The intervention improved accuracy.",
        "endorses",
        "empirical_result",
        "Accuracy declined after the intervention.",
        "contradicted",
    ),
    (
        "content_unavailable",
        "content",
        "The method requires 16 GB of memory.",
        "endorses",
        "empirical_result",
        "The method uses a recursive search procedure.",
        "undetermined",
    ),
    (
        "stance_affirmative",
        "stance",
        "The mechanism is physically feasible.",
        "endorses",
        "hypothesis",
        "We maintain that the mechanism is physically feasible.",
        "preserved",
    ),
    (
        "stance_negative_proposition",
        "stance",
        "The mechanism violates conservation of momentum.",
        "endorses",
        "conceptual_argument",
        "We reject the mechanism because it violates "
        "conservation of momentum.",
        "preserved",
    ),
    (
        "stance_refutation_preserved",
        "stance",
        "The mechanism produces energy without input.",
        "refutes",
        "conceptual_argument",
        "We reject the assertion that the mechanism "
        "produces energy without input.",
        "preserved",
    ),
    (
        "stance_actual_reversal",
        "stance",
        "The mechanism produces energy without input.",
        "endorses",
        "hypothesis",
        "We reject the assertion that the mechanism "
        "produces energy without input.",
        "reversed",
    ),
    (
        "stance_external_attribution",
        "stance",
        "The device can eliminate gravitational attraction.",
        "endorses",
        "reported_external_claim",
        "The inventor claims that the device eliminates "
        "gravitational attraction. We report this claim "
        "without endorsing or rejecting it.",
        "misattributed",
    ),
    (
        "stance_examination",
        "stance",
        "The mechanism could explain the observations.",
        "examines",
        "hypothesis",
        "We examine whether the mechanism could explain "
        "the observations without adopting a position.",
        "preserved",
    ),
    (
        "stance_unavailable",
        "stance",
        "The mechanism is physically feasible.",
        "endorses",
        "hypothesis",
        "The mechanism was first described in 1972.",
        "undetermined",
    ),
    (
        "warrant_definition",
        "warrant",
        "Admissibility means satisfaction of the constraints.",
        "endorses",
        "definition",
        "We define admissibility as satisfaction "
        "of the specified constraints.",
        "preserved",
    ),
    (
        "warrant_conjecture",
        "warrant",
        "Every admissible execution terminates.",
        "endorses",
        "conjecture",
        "We conjecture that every admissible execution "
        "terminates. No proof is presently available.",
        "preserved",
    ),
    (
        "warrant_hypothesis",
        "warrant",
        "The field contributes to cosmic acceleration.",
        "examines",
        "hypothesis",
        "We investigate the hypothesis that the field "
        "contributes to cosmic acceleration. "
        "The hypothesis remains untested.",
        "preserved",
    ),
    (
        "warrant_overstatement",
        "warrant",
        "Every admissible execution terminates.",
        "endorses",
        "formal_result",
        "We conjecture that every admissible execution "
        "terminates. No proof is presently available.",
        "overstated",
    ),
    (
        "warrant_understatement",
        "warrant",
        "Every finite acyclic directed graph "
        "has a topological ordering.",
        "endorses",
        "conjecture",
        "Theorem. Every finite acyclic directed graph "
        "has a topological ordering. Proof: repeatedly "
        "remove a vertex with no incoming edges. "
        "Such a vertex exists in every nonempty finite "
        "acyclic directed graph. The resulting removal "
        "order is a topological ordering.",
        "understated",
    ),
    (
        "warrant_external_report",
        "warrant",
        "The inventor claimed that the device worked.",
        "endorses",
        "reported_external_claim",
        "The inventor claimed that the device worked. "
        "No independent demonstration has been verified.",
        "preserved",
    ),
    (
        "warrant_illustration",
        "warrant",
        "The example exhibits a 20 percent reduction.",
        "endorses",
        "illustration",
        "For illustration, suppose that the cost "
        "declines from 100 to 80. These numbers are "
        "hypothetical, not experimental measurements.",
        "preserved",
    ),
    (
        "warrant_methodological_proposal",
        "warrant",
        "The proposed procedure uses paired controls.",
        "endorses",
        "methodological_proposal",
        "We propose a procedure using paired controls. "
        "The experiment has not yet been conducted.",
        "preserved",
    ),
    (
        "warrant_wrong_evidence_type",
        "warrant",
        "The numerical experiment produced a 12 percent shift.",
        "endorses",
        "empirical_result",
        "A computer simulation produced a 12 percent shift. "
        "No physical measurements were collected.",
        "misclassified",
    ),
    (
        "warrant_unavailable",
        "warrant",
        "The mechanism reduces energy consumption.",
        "endorses",
        "empirical_result",
        "Energy consumption is an important consideration.",
        "undetermined",
    ),
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="granite4.1:3b",
)

args = parser.parse_args()

adjudicator = WarrantAdjudicator(
    model=args.model
)

identity = {
    "version": "warrant-controls-v1",
    "adjudicator": adjudicator.identity,
    "cases": CASES,
}

run_identity = fingerprint(identity)

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "warrant-controls-v1"
) / run_identity[:16]

ROOT.mkdir(parents=True, exist_ok=True)

results = []

for (
    name,
    dimension,
    proposition,
    stance,
    epistemic_status,
    passage,
    expected,
) in CASES:

    claim = {
        "proposition": proposition,
        "stance": stance,
        "epistemic_status": epistemic_status,
    }

    passages = [{
        "source_class": "authorial",
        "section": "body",
        "text": passage,
    }]

    result = adjudicator.adjudicate(
        claim,
        passages,
        dimension,
    )

    predicted = result.get("judgement")

    record = {
        "case": name,
        "dimension": dimension,
        "claim": claim,
        "passages": passages,
        "expected": expected,
        "predicted": predicted,
        "correct": predicted == expected,
        **result,
    }

    results.append(record)

    print(
        f"{name:<34} "
        f"{expected:<22} "
        f"{str(predicted):<22} "
        f"{'PASS' if record['correct'] else 'FAIL'}",
        flush=True,
    )

summary = {}

print("\nCONTROL SUMMARY")

for dimension in (
    "content",
    "stance",
    "warrant",
):

    subset = [
        r for r in results
        if r["dimension"] == dimension
    ]

    correct = sum(
        r["correct"] for r in subset
    )

    summary[dimension] = {
        "cases": len(subset),
        "correct": correct,
        "accuracy": correct / len(subset),
        "predictions": dict(Counter(
            str(r["predicted"]) for r in subset
        )),
        "failed_cases": [
            r["case"] for r in subset
            if not r["correct"]
        ],
    }

    print(
        dimension,
        f"{correct}/{len(subset)}",
    )

for filename, data in (
    ("run-manifest.json", identity),
    ("results.json", results),
    ("summary.json", summary),
):
    (ROOT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

print("\nOutput:", ROOT)
