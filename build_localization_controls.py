"""Construct verbatim proposition-localization controls."""

import json
import hashlib
from pathlib import Path

SOURCE = Path(
    "benchmarks/proposition-conditioned-provenance-v1.json"
)

OUTPUT = Path(
    "benchmarks/provenance-localization-v1.json"
)

benchmark = json.loads(SOURCE.read_text())

cases = []

for original in benchmark["cases"]:

    family = original["family"]

    if family not in {
        "mixed_provenance",
        "hypothetical_construction",
    }:
        continue

    passage = original["passages"][0]["text"]

    if family == "mixed_provenance":
        boundary = "Separately, an executed"

    else:
        boundary = "Separately, we ran"

    assert passage.count(boundary) == 1

    split = passage.index(boundary)

    first = passage[:split].strip()
    second = passage[split:].strip()

    target_number = int(
        original["case_id"].rsplit("-", 1)[1]
    )

    assert target_number in {1, 2}

    spans = [first, second]

    target = spans[target_number - 1]
    competing = spans[2 - target_number]

    for condition, text in (
        ("O2", target),
        ("O3", competing),
    ):

        assert text in passage

        start = passage.index(text)

        record = {
            **original,
            "case_id": (
                original["case_id"] + "-" + condition
            ),
            "original_case_id": original["case_id"],
            "condition": condition,
            "passages": [{
                **original["passages"][0],
                "text": text,
            }],
            "source_span": {
                "char_start": start,
                "char_end": start + len(text),
                "sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
            },
            "original_expected_properties": (
                original["expected_properties"]
            ),
            "original_expected_category": (
                original["expected_category"]
            ),
        }

        if condition == "O3":

            # Competing evidence is a negative control.
            # Do not assume that it explicitly negates
            # every property of the target proposition.

            record["expected_properties"] = None
            record["expected_category"] = None

        cases.append(record)

assert len(cases) == 80

assert len({
    c["case_id"] for c in cases
}) == 80

result = {
    "version": "provenance-localization-v1",
    "author": "Flyxion",
    "status": "exploratory_diagnostic",
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "cases": cases,
}

assert not OUTPUT.exists()

OUTPUT.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
)

print("Cases:", len(cases))
print("Target-localized:", sum(
    c["condition"] == "O2" for c in cases
))
print("Competing evidence:", sum(
    c["condition"] == "O3" for c in cases
))
print("Output:", OUTPUT)
