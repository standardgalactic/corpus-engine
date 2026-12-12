#!/usr/bin/env python3

import json
import re
from pathlib import Path
from collections import Counter

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

SOURCE = (
    BASE / "natural-manuscript-registry-v1"
    / "ab968099f75fb0b8"
)

RUN = (
    BASE / "natural-proposition-extraction-v1"
    / "e8fa4b8053bb0974"
)

OUTPUT = RUN / "contextual-integrity-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

NEGATION = re.compile(
    r"\b(?:no|not|never|neither|nor|without|"
    r"cannot|unable|absence|absent|"
    r"fails?\s+to|failed\s+to|"
    r"lack|lacks|lacking|lacked|"
    r"unsupported|unverified|uncorroborated)\b",
    re.IGNORECASE,
)

MODALITY = re.compile(
    r"\b(?:may|might|could|would|possibly|"
    r"hypothetical|hypothetically|"
    r"conjecture|conjectured|"
    r"proposed|purported|alleged|"
    r"claimed|reportedly|if|assuming)\b",
    re.IGNORECASE,
)

BOUNDARY = re.compile(
    r'(?<=[.!?])\s+(?=[A-Z])'
)

REGRESSION_ID = (
    "3402fcf71efee3d5a898b52b759a5aa0a"
    "139bacec2f9a5f0b5ce8f9607909ad7"
)


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True)
        + "\n"
    )


def sentence_context(text, start, end):
    boundaries = (
        [0]
        + [m.end() for m in BOUNDARY.finditer(text)]
        + [len(text)]
    )

    left = max(b for b in boundaries if b <= start)
    right = min(b for b in boundaries if b >= end)

    return left, right


def markers(pattern, text):
    return sorted({
        m.group().lower()
        for m in pattern.finditer(text)
    })


documents = {
    d["document_id"]: d
    for d in load(SOURCE / "manuscripts.json")
}

passages = {
    p["passage_id"]: p
    for p in load(SOURCE / "passage-registry.json")
}

propositions = load(
    RUN / "full/proposition-registry.json"
)

records = []
counts = Counter()
section_counts = Counter()

for p in propositions:

    doc = documents[p["document_id"]]
    section = p["section"]
    text = doc["sections"][section]["text"]

    start = p["excerpt_char_start"]
    end = p["excerpt_char_end"]

    excerpt = text[start:end]

    if excerpt != p["source_excerpt"]:
        raise ValueError(
            f"Source mismatch: {p['proposition_id']}"
        )

    left, right = sentence_context(
        text, start, end
    )

    sentence = text[left:right].strip()
    prefix = text[left:start]
    suffix = text[end:right]

    origin_ids = p.get("origin_passage_ids") or [
        p["origin_passage_id"]
    ]

    origin_records = []

    for pid in origin_ids:

        origin = passages[pid]

        origin_records.append({
            "passage_id": pid,
            "char_start": origin["char_start"],
            "char_end": origin["char_end"],
            "sentence_start_available":
                origin["char_start"] <= left,
            "sentence_end_available":
                origin["char_end"] >= right,
            "negation_markers":
                markers(NEGATION, origin["text"]),
            "modality_markers":
                markers(MODALITY, origin["text"]),
            "text": origin["text"],
        })

    omitted_negation = markers(
        NEGATION, prefix + " " + suffix
    )

    omitted_modality = markers(
        MODALITY, prefix + " " + suffix
    )

    proposition_negation = markers(
        NEGATION, p["proposition"]
    )

    flags = []

    if left < start:
        flags.append("sentence_prefix_omitted")

    if right > end:
        flags.append("sentence_suffix_omitted")

    if omitted_negation:
        flags.append("negation_outside_excerpt")

    if omitted_modality:
        flags.append("modality_outside_excerpt")

    if omitted_negation and not proposition_negation:
        flags.append("possible_polarity_loss")

    if any(
        not o["sentence_start_available"]
        for o in origin_records
    ):
        flags.append("input_sentence_start_truncated")

    if any(
        not o["sentence_end_available"]
        for o in origin_records
    ):
        flags.append("input_sentence_end_truncated")

    record = {
        "proposition_id": p["proposition_id"],
        "document_id": p["document_id"],
        "title": doc["title"],
        "section": section,
        "proposition": p["proposition"],
        "source_excerpt": excerpt,
        "excerpt_char_start": start,
        "excerpt_char_end": end,
        "sentence_char_start": left,
        "sentence_char_end": right,
        "sentence_context": sentence,
        "omitted_prefix": prefix,
        "omitted_suffix": suffix,
        "omitted_negation": omitted_negation,
        "omitted_modality": omitted_modality,
        "proposition_negation": proposition_negation,
        "origins": origin_records,
        "flags": flags,
        "semantic_fidelity_verified": False,
    }

    records.append(record)

    counts.update(flags)

    if "possible_polarity_loss" in flags:
        section_counts[section] += 1


queue = [
    r for r in records
    if "possible_polarity_loss" in r["flags"]
]

regression = next(
    r for r in records
    if r["proposition_id"] == REGRESSION_ID
)

summary = {
    "version": "contextual-integrity-v1",
    "propositions": len(records),
    "literal_span_mismatches": 0,
    "flag_counts": dict(counts),
    "possible_polarity_loss": len(queue),
    "possible_polarity_loss_fraction":
        len(queue) / len(records),
    "possible_polarity_loss_by_section":
        dict(section_counts),
    "known_regression_detected":
        "possible_polarity_loss" in regression["flags"],
    "semantic_error_rate_established": False,
}

save(OUTPUT / "context-audit.json", records)
save(OUTPUT / "polarity-review-queue.json", queue)
save(OUTPUT / "known-regression.json", regression)
save(OUTPUT / "summary.json", summary)

print(json.dumps(summary, indent=2))

print("\nKNOWN REGRESSION")
print(json.dumps(regression, indent=2))

print("\nOutput:", OUTPUT)
