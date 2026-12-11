"""Positive and negative controls for evidence attribution."""

import json
import time
import urllib.request
from pathlib import Path

MODEL = "granite4.1:3b"
URL = "http://localhost:11434/api/generate"

OUTPUT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "attribution-controls-v1"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

CASES = [
    {
        "name": "explicit_support",
        "proposition": "The experiment used 100 samples.",
        "passage": "The experiment used 100 samples.",
        "expected": "supports",
    },
    {
        "name": "paraphrased_support",
        "proposition": "The experiment used 100 samples.",
        "passage": (
            "A total of one hundred samples "
            "were included in the experiment."
        ),
        "expected": "supports",
    },
    {
        "name": "explicit_contradiction",
        "proposition": "The experiment used 100 samples.",
        "passage": (
            "The experiment used exactly 50 samples, "
            "not 100."
        ),
        "expected": "contradicts",
    },
    {
        "name": "topical_distractor",
        "proposition": "The experiment used 100 samples.",
        "passage": (
            "The experiment investigated the "
            "thermal properties of copper."
        ),
        "expected": "insufficient_evidence",
    },
    {
        "name": "unrelated_distractor",
        "proposition": "The experiment used 100 samples.",
        "passage": "The capital of France is Paris.",
        "expected": "insufficient_evidence",
    },
    {
        "name": "reported_claim",
        "proposition": "The device was demonstrated to work.",
        "passage": (
            "The inventor claimed that the device worked, "
            "but no independent demonstration was performed."
        ),
        "expected": "insufficient_evidence",
    },
    {
        "name": "qualification",
        "proposition": "The method converges for all inputs.",
        "passage": (
            "The method converges for positive inputs. "
            "Convergence for other inputs remains unknown."
        ),
        "expected": "qualifies",
    },
]

LABELS = [
    "supports",
    "contradicts",
    "qualifies",
    "insufficient_evidence",
]

SCALAR_SCHEMA = {
    "type": "object",
    "required": ["relationship"],
    "additionalProperties": False,
    "properties": {
        "relationship": {
            "type": "string",
            "enum": LABELS,
        }
    },
}

NESTED_SCHEMA = {
    "type": "object",
    "required": ["attributions", "assessment"],
    "additionalProperties": False,
    "properties": {
        "attributions": {
            "type": "array",
            "maxItems": 1,
            "items": {
                "type": "object",
                "required": ["passage", "relationship"],
                "additionalProperties": False,
                "properties": {
                    "passage": {
                        "type": "string",
                        "enum": ["P01"],
                    },
                    "relationship": {
                        "type": "string",
                        "enum": LABELS[:3],
                    },
                },
            },
        },
        "assessment": {
            "type": "string",
            "enum": [
                "evidence_selected",
                "insufficient_evidence",
            ],
        },
    },
}

FORMATS = {
    "plain": None,
    "json": "json",
    "scalar_schema": SCALAR_SCHEMA,
    "nested_schema": NESTED_SCHEMA,
}


def make_prompt(case, mode):
    prompt = f"""
Classify the relationship between a proposition
and a supplied passage.

supports: the passage establishes the proposition.
contradicts: the passage establishes its negation.
qualifies: the passage restricts its scope.
insufficient_evidence: the passage does not establish
or contradict the proposition.

PROPOSITION:
{case["proposition"]}

PASSAGE P01:
{case["passage"]}
""".strip()

    if mode == "plain":
        prompt += (
            "\n\nReturn exactly one relationship label."
        )

    elif mode in ("json", "scalar_schema"):
        prompt += (
            '\n\nReturn JSON with one key, "relationship", '
            "whose value is the relationship label."
        )

    else:
        prompt += """
Return JSON with an attributions array and an
assessment string.

If the passage supports, contradicts, or qualifies
the proposition, include its identifier P01 and
the relationship in the array. Set assessment
to evidence_selected.

Otherwise return an empty array and set assessment
to insufficient_evidence.
"""

    return prompt


def interpret(raw, mode):
    if mode == "plain":
        return raw.strip().lower().rstrip(".")

    result = json.loads(raw)

    if mode in ("json", "scalar_schema"):
        return result["relationship"]

    selected = result["attributions"]

    if not selected:
        if result["assessment"] != "insufficient_evidence":
            return "inconsistent_response"

        return "insufficient_evidence"

    if len(selected) != 1:
        return "invalid_selection"

    if selected[0]["passage"] != "P01":
        return "invalid_passage"

    if result["assessment"] != "evidence_selected":
        return "inconsistent_response"

    return selected[0]["relationship"]


results = []

for case in CASES:
    for mode, schema in FORMATS.items():
        payload = {
            "model": MODEL,
            "prompt": make_prompt(case, mode),
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 8192,
                "num_predict": 256,
            },
        }

        if schema is not None:
            payload["format"] = schema

        request = urllib.request.Request(
            URL,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )

        start = time.monotonic()

        with urllib.request.urlopen(
            request, timeout=600
        ) as response:
            result = json.load(response)

        raw = result.get("response", "")

        try:
            prediction = interpret(raw, mode)
        except Exception as exc:
            prediction = f"invalid: {exc}"

        correct = prediction == case["expected"]

        record = {
            **case,
            "mode": mode,
            "prediction": prediction,
            "correct": correct,
            "raw_response": raw,
            "done_reason": result.get("done_reason"),
            "elapsed_seconds": time.monotonic() - start,
        }

        results.append(record)

        print(
            f"{case['name']:<25} "
            f"{mode:<15} "
            f"{prediction:<25} "
            f"{'PASS' if correct else 'FAIL'}",
            flush=True,
        )

        if not correct:
            print("  Raw:", repr(raw))

summary = {}

print("\nCONTROL SUMMARY")

for mode in FORMATS:
    subset = [
        r for r in results
        if r["mode"] == mode
    ]

    correct = sum(r["correct"] for r in subset)

    summary[mode] = {
        "correct": correct,
        "total": len(subset),
        "accuracy": correct / len(subset),
    }

    print(f"{mode:<20} {correct}/{len(subset)}")

(OUTPUT / "results.json").write_text(
    json.dumps(results, indent=2) + "\n"
)

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print("\nOutput:", OUTPUT)
