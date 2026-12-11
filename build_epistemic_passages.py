"""Construct a deterministic, provenance-aware passage registry."""

import hashlib
import json
import re
from pathlib import Path

from corpus_configuration import inventory_directory


ENGINE = Path(__file__).resolve().parent
INVENTORY = inventory_directory()

EXPERIMENT = (
    ENGINE / "experiments"
    / "representational-sufficiency"
)

PREVIOUS = (
    EXPERIMENT / "epistemic-reconstruction"
    / "epistemic-pilot-v1"
    / "3af0eab965d2671a"
)

OUTPUT = (
    EXPERIMENT / "epistemic-reconstruction"
    / "epistemic-pilot-v2"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET_WORDS = 100
OVERLAP_WORDS = 20

SECTIONS = (
    ("title", "P0", "authorial"),
    ("abstract", "P1", "authorial"),
    ("introduction", "P2", "authorial"),
    ("conclusion", "P3", "authorial"),
    ("hierarchical_summary", "P4", "generated"),
    ("body", "P5", "authorial"),
)


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def digest(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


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


def segment(text):
    words = list(re.finditer(r"\S+", text))

    if not words:
        return

    start = 0

    while start < len(words):
        end = min(
            start + TARGET_WORDS,
            len(words),
        )

        char_start = words[start].start()
        char_end = words[end - 1].end()

        yield {
            "word_start": start,
            "word_end": end,
            "char_start": char_start,
            "char_end": char_end,
            "text": text[char_start:char_end],
        }

        if end == len(words):
            break

        start = end - OVERLAP_WORDS


pilot = read_json(
    PREVIOUS / "pilot-manuscripts.json"
)

assert len(pilot) == 10

ids = {
    r["document_id"] for r in pilot
}

documents = {
    r["id"]: r
    for r in read_jsonl(
        INVENTORY / "eligible-documents.jsonl"
    )
    if r["id"] in ids
}

assert set(documents) == ids

relative = (
    Path("representations")
    / "hierarchical-population-v1"
    / "192e0f320c52ae69"
    / "full"
    / "representations.jsonl"
)

candidates = list({
    (root / relative).resolve()
    for root in (INVENTORY, EXPERIMENT)
    if (root / relative).is_file()
})

assert len(candidates) == 1

summaries = {
    r["document_id"]: r["text"]
    for r in read_jsonl(candidates[0])
    if r["condition"] == "I"
    and r["status"] == "ok"
    and r["document_id"] in ids
}

assert set(summaries) == ids

registry = []
manifest = []

for record in pilot:
    doc_id = record["document_id"]
    doc = documents[doc_id]

    sources = {
        **doc,
        "hierarchical_summary": summaries[doc_id],
    }

    document_passages = []

    for section, stage, source_class in SECTIONS:
        text = sources[section]
        source_hash = digest(text)

        for i, passage in enumerate(segment(text)):
            identity = digest(
                f"{doc_id}\n"
                f"{section}\n"
                f"{source_hash}\n"
                f"{passage['char_start']}\n"
                f"{passage['char_end']}"
            )

            entry = {
                "passage_id": identity,
                "document_id": doc_id,
                "section": section,
                "first_disclosure_stage": stage,
                "source_class": source_class,
                "source_sha256": source_hash,
                "passage_sha256": digest(
                    passage["text"]
                ),
                "section_passage_index": i,
                **passage,
            }

            assert (
                text[
                    entry["char_start"]:
                    entry["char_end"]
                ]
                == entry["text"]
            )

            document_passages.append(entry)

    registry.extend(document_passages)

    manifest.append({
        "document_id": doc_id,
        "title": record["title"],
        "passages": len(document_passages),
        "authorial_passages": sum(
            p["source_class"] == "authorial"
            for p in document_passages
        ),
        "generated_passages": sum(
            p["source_class"] == "generated"
            for p in document_passages
        ),
    })

    print(
        f"{len(document_passages):>5} passages | "
        f"{record['title']}"
    )

assert len({
    p["passage_id"] for p in registry
}) == len(registry)

write_json(
    OUTPUT / "passage-registry.json",
    registry,
)

write_json(
    OUTPUT / "passage-manifest.json",
    {
        "version": "passage-registry-v1",
        "segmentation": "overlapping_word_windows",
        "target_words": TARGET_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "documents": manifest,
        "total_passages": len(registry),
        "registry_sha256": digest(
            json.dumps(
                registry,
                sort_keys=True,
                ensure_ascii=False,
            )
        ),
    },
)

print("\nTotal passages:", len(registry))
print("Output:", OUTPUT)
