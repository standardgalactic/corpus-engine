"""Construct a source-grounded natural manuscript registry."""

import hashlib
import json
import os
import re
from pathlib import Path
from collections import Counter

from corpus_configuration import inventory_directory

VERSION = "natural-manuscript-registry-v1"

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

PREVIOUS = (
    BASE
    / "epistemic-pilot-v1"
    / "3af0eab965d2671a"
)

OUTPUT = BASE / VERSION

WINDOW_WORDS = 150
OVERLAP_WORDS = 30

SECTIONS = (
    "title",
    "abstract",
    "introduction",
    "conclusion",
    "body",
)


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def fingerprint(value):
    return text_hash(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
        )
    )


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as f:

        json.dump(
            value,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    temporary.replace(path)


def passage_windows(text):

    words = list(re.finditer(r"\S+", text))

    if not words:
        return

    stride = WINDOW_WORDS - OVERLAP_WORDS

    for start in range(0, len(words), stride):

        end = min(
            start + WINDOW_WORDS,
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


pilot_path = PREVIOUS / "pilot-manuscripts.json"
previous_manifest_path = PREVIOUS / "run-manifest.json"

pilot = read_json(pilot_path)
previous_manifest = read_json(previous_manifest_path)

pilot_ids = [
    record["document_id"]
    for record in pilot
]

assert len(pilot_ids) == 10
assert len(set(pilot_ids)) == 10

assert pilot_ids == previous_manifest["pilot_ids"]

inventory = inventory_directory()

documents_path = (
    inventory / "eligible-documents.jsonl"
)

documents = {}

with documents_path.open() as f:

    for line in f:

        if not line.strip():
            continue

        record = json.loads(line)

        if record["id"] in pilot_ids:

            assert record["id"] not in documents

            documents[record["id"]] = record

assert set(documents) == set(pilot_ids)

assert (
    file_hash(documents_path)
    == previous_manifest["documents_sha256"]
), "Extraction inventory differs from original pilot"

identity = {
    "version": VERSION,
    "previous_run": previous_manifest["run_identity"],
    "pilot_sha256": file_hash(pilot_path),
    "documents_sha256": file_hash(documents_path),
    "window_words": WINDOW_WORDS,
    "overlap_words": OVERLAP_WORDS,
    "sections": list(SECTIONS),
    "code_sha256": file_hash(Path(__file__)),
}

run_identity = fingerprint(identity)

RUN = OUTPUT / run_identity[:16]

manuscripts = []
passages = []

for selected in pilot:

    doc_id = selected["document_id"]
    document = documents[doc_id]

    manuscript = {
        "document_id": doc_id,
        "leakage_group_id": selected["leakage_group_id"],
        "title": document["title"],
        "author": document["author"],
        "date": document["date"],
        "paths": document["paths"],
        "file_sha256": document["file_sha256"],
        "word_counts": document["word_counts"],
        "sections": {},
    }

    print("\nMANUSCRIPT:", document["title"])

    for section in SECTIONS:

        text = document.get(section, "") or ""
        source_sha256 = text_hash(text)

        manuscript["sections"][section] = {
            "text": text,
            "sha256": source_sha256,
            "words": len(text.split()),
            "characters": len(text),
        }

        count = 0

        for window in passage_windows(text):

            passage_identity = {
                "document_id": doc_id,
                "section": section,
                "source_sha256": source_sha256,
                "char_start": window["char_start"],
                "char_end": window["char_end"],
            }

            passage = {
                **passage_identity,
                **window,
                "passage_id": fingerprint(
                    passage_identity
                ),
                "passage_sha256": text_hash(
                    window["text"]
                ),
                "source_class": "authorial_document",
                "coordinate_system": (
                    "extracted_section_characters"
                ),
                "section_passage_index": count,
            }

            assert (
                text[
                    passage["char_start"]:
                    passage["char_end"]
                ]
                == passage["text"]
            )

            passages.append(passage)

            count += 1

        print(
            f"  {section:<16}"
            f"{len(text.split()):>8} words"
            f"{count:>6} passages"
        )

    manuscripts.append(manuscript)

assert len({
    p["passage_id"] for p in passages
}) == len(passages)

section_counts = Counter(
    p["section"] for p in passages
)

summary = {
    "manuscripts": len(manuscripts),
    "passages": len(passages),
    "passages_by_section": dict(section_counts),
    "source_words": sum(
        section["words"]
        for manuscript in manuscripts
        for section in manuscript["sections"].values()
    ),
    "passage_words": sum(
        len(p["text"].split())
        for p in passages
    ),
    "unique_passage_texts": len({
        p["passage_sha256"] for p in passages
    }),
}

write_json(
    RUN / "run-manifest.json",
    {
        **identity,
        "run_identity": run_identity,
    },
)

write_json(
    RUN / "manuscripts.json",
    manuscripts,
)

write_json(
    RUN / "passage-registry.json",
    passages,
)

write_json(
    RUN / "summary.json",
    summary,
)

print("\nNATURAL MANUSCRIPT REGISTRY")
print(json.dumps(summary, indent=2))

print("\nOutput:", RUN)
