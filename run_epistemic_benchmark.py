"""Execute the frozen contrastive epistemic benchmark."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from corpus_engine.epistemic.adjudication import (
    WarrantAdjudicator,
)

from corpus_engine.epistemic.reconstruction import (
    IndependentReconstructor,
)

from corpus_engine.epistemic.comparison import (
    compare_stance,
    compare_warrant,
    VERSION as COMPARISON_VERSION,
)

from corpus_engine.epistemic.classification import (
    fingerprint,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    choices=("granite4.1:3b", "granite4.1:8b"),
    required=True,
)

parser.add_argument(
    "--architecture",
    choices=("comparative", "independent"),
    required=True,
)

args = parser.parse_args()

SOURCE = Path(
    "benchmarks/epistemic-contrastive-v1.json"
)

benchmark = json.loads(SOURCE.read_text())
cases = benchmark["cases"]

engine = (
    WarrantAdjudicator(model=args.model)
    if args.architecture == "comparative"
    else IndependentReconstructor(model=args.model)
)

identity = {
    "version": "contrastive-benchmark-run-v1",
    "architecture": args.architecture,
    "engine": engine.identity,
    "benchmark_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "comparison_version": COMPARISON_VERSION,
    "comparison_code_sha256": hashlib.sha256(
        Path(
            "corpus_engine/epistemic/comparison.py"
        ).read_bytes()
    ).hexdigest(),
}

run_identity = fingerprint(identity)

ROOT = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction/"
    "contrastive-benchmark-v1"
) / run_identity[:16]

ROOT.mkdir(parents=True, exist_ok=True)


def write_json(path, value):

    path.parent.mkdir(parents=True, exist_ok=True)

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


write_json(
    ROOT / "run-manifest.json",
    {
        **identity,
        "run_identity": run_identity,
    },
)

results = []
start = time.monotonic()

for case in cases:

    checkpoint = (
        ROOT / "completed"
        / f"{case['case_id']}.json"
    )

    if checkpoint.exists():

        record = json.loads(checkpoint.read_text())

        assert record["run_identity"] == run_identity
        assert record["case_id"] == case["case_id"]

    else:

        claim = case["claim"]
        dimension = case["dimension"]

        category = None
        comparison = None

        try:

            if args.architecture == "comparative":

                response = engine.adjudicate(
                    claim,
                    case["passages"],
                    dimension,
                )

                comparison = response.get("judgement")

            else:

                response = engine.reconstruct(
                    claim,
                    case["passages"],
                    dimension,
                )

                category = response.get("classification")

                if response["status"] == "ok":

                    if dimension == "stance":
                        comparison = compare_stance(
                            claim["stance"],
                            category,
                        )

                    else:
                        comparison = compare_warrant(
                            claim["epistemic_status"],
                            category,
                        )

        except Exception as exc:

            response = {
                "status": "request_failed",
                "error": repr(exc),
            }

        record = {
            **case,
            "run_identity": run_identity,
            "architecture": args.architecture,
            "model": args.model,
            "response": response,
            "predicted_category": category,
            "predicted_comparison": comparison,
            "comparison_correct": (
                response["status"] == "ok"
                and comparison == case["expected_comparison"]
            ),
            "category_correct": (
                category == case["expected_category"]
                if args.architecture == "independent"
                else None
            ),
        }

        write_json(checkpoint, record)

    results.append(record)

    print(
        f"{len(results):>3}/{len(cases)} | "
        f"{case['case_id']:<25} | "
        f"{str(record['predicted_comparison']):<20} | "
        f"{'PASS' if record['comparison_correct'] else 'FAIL'}",
        flush=True,
    )

write_json(ROOT / "results.json", results)

print(
    "\nInvocation seconds:",
    time.monotonic() - start,
)

print("Output:", ROOT)
