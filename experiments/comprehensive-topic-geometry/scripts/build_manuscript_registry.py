#!/usr/bin/env python3

import json
import hashlib
import re
import unicodedata

from pathlib import Path
from collections import Counter

BASE = Path("experiments/comprehensive-topic-geometry")
REGISTRY = BASE / "registry"
SOURCE_CACHE = BASE / "texts/source-cache"

INVENTORY = Path.home() / "corpus-inventory/chronology/derived"

CHRONOLOGY = INVENTORY / "augmented-chronology-v6.jsonl"
ARTIFACTS = INVENTORY / "unified-chronology-v5.jsonl"

DOCUMENTS = Path(
    "experiments/representational-sufficiency/"
    "inventory-v4/documents.jsonl"
)

PDF_REGISTRY = REGISTRY / "pdf-text-registry.jsonl"
EXCLUSIONS = REGISTRY / "analytical-exclusions.jsonl"

SOURCE_CACHE.mkdir(parents=True, exist_ok=True)

VERSION = "canonical-manuscript-registry-v1"

def load(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]

def write_jsonl(path, records):
    temp = path.with_suffix(".tmp")

    with temp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(
                record, ensure_ascii=False
            ) + "\n")

    temp.replace(path)

def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", "")
    text = text.replace("\u00ad", "")
    return text.strip()

def count_words(text):
    return len(re.findall(r"\w+", text))

def group_id(group):
    members = sorted(group["artifact_ids"])

    return hashlib.sha256(
        "\n".join(members).encode("utf-8")
    ).hexdigest()

groups = load(CHRONOLOGY)

artifacts = {
    r["artifact_id"]: r
    for r in load(ARTIFACTS)
}

documents = {
    r["id"]: r
    for r in load(DOCUMENTS)
}

pdfs = {
    r["artifact_id"]: r
    for r in load(PDF_REGISTRY)
}

excluded_ids = {
    r["artifact_id"]
    for r in load(EXCLUSIONS)
    if r["decision"] == "exclude_from_topic_geometry"
}

def pdf_candidate(artifact):

    aid = artifact["artifact_id"]
    record = pdfs.get(aid)

    if not record:
        return None, "missing_pdf_extraction"

    if record["status"] not in {
        "extracted", "short_text"
    }:
        return None, record["status"]

    raw_path = record.get("text_path")

    if not raw_path:
        return None, "missing_text_path"

    path = Path(raw_path)

    if not path.is_file():
        return None, "missing_cached_text"

    if sha256_file(path) != record.get("text_sha256"):
        return None, "cached_text_hash_mismatch"

    words = record.get("words", 0)

    if words < 100:
        return None, "short_pdf_text"

    try:
        pages = int(record.get("pages") or 0)
    except (TypeError, ValueError):
        pages = 0

    nonempty = record.get(
        "nonempty_page_segments", 0
    )

    coverage = nonempty / pages if pages else None
    density = words / pages if pages else None

    flags = []

    if coverage is not None and coverage < 0.5:
        flags.append("low_page_coverage")

    if density is not None and density < 30:
        flags.append("low_word_density")

    chars = record.get("characters", 0)

    if chars and (
        record.get("replacement_characters", 0)
        / chars > 0.01
    ):
        flags.append("high_replacement_character_rate")

    return {
        "artifact_id": aid,
        "representation": "pdf_fulltext",
        "priority": 1 if not flags else 5,
        "text_path": str(path),
        "text_sha256": record["text_sha256"],
        "words": words,
        "pages": pages,
        "page_coverage": coverage,
        "words_per_page": density,
        "quality_flags": flags,
        "completeness_verified": False,
    }, None

def source_candidates(artifact):

    aid = artifact["artifact_id"]
    did = artifact.get("document_id")

    doc = documents.get(did)

    if doc is None:
        return [], "missing_extracted_document"

    candidates = []

    fields = [
        ("document_text", 2, 100),
        ("body", 3, 100),
        ("introduction", 6, 100),
        ("abstract", 7, 50),
    ]

    for field, priority, minimum in fields:

        raw = doc.get(field) or ""

        if not isinstance(raw, str):
            continue

        text = normalize(raw)
        words = count_words(text)

        if words < minimum:
            continue

        data = text.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()

        path = SOURCE_CACHE / f"{digest}.txt"

        if not path.exists():
            temp = path.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(path)

        if sha256_file(path) != digest:
            raise RuntimeError(
                f"Source cache corruption: {path}"
            )

        dependencies = (
            doc.get("external_dependencies") or []
        )

        flags = []

        if dependencies:
            flags.append(
                "external_dependencies_present"
            )

        if field in {"abstract", "introduction"}:
            flags.append(
                "partial_manuscript_representation"
            )

        if dependencies and field in {
            "document_text", "body"
        }:
            priority = 4

        candidates.append({
            "artifact_id": aid,
            "document_id": did,
            "representation": f"latex_{field}",
            "priority": priority,
            "text_path": str(path),
            "text_sha256": digest,
            "words": words,
            "quality_flags": flags,
            "completeness_verified": False,
        })

    return candidates, (
        None if candidates else "no_usable_source_text"
    )

registry = []
excluded = []
unresolved = []

for group in groups:

    title = group.get("title") or ""
    members = group["artifact_ids"]
    gid = group_id(group)

    base_record = {
        "version": VERSION,
        "manuscript_id": gid,
        "title": title,
        "date": group.get("chronological_start"),
        "date_basis": group.get("chronological_basis"),
        "date_precision": group.get(
            "chronological_precision"
        ),
        "artifact_ids": members,
        "bibliographic_identity_verified": False,
    }

    flags = group.get("structural_review_flags", [])

    reason = None

    if "parameterized_title" in flags:
        reason = "structural_preamble"

    elif excluded_ids.intersection(members):
        reason = "analytical_exclusion"

    elif title.strip().casefold() == "authored titles":
        reason = "bibliographic_compilation"

    if reason:
        excluded.append({
            **base_record,
            "status": "excluded",
            "reason": reason,
        })
        continue

    candidates = []
    failures = []

    for aid in members:

        artifact = artifacts[aid]

        if artifact["artifact_type"] == "pdf":

            candidate, error = pdf_candidate(artifact)

            if candidate:
                candidates.append(candidate)

        elif artifact["artifact_type"] == "latex_document":

            available, error = source_candidates(
                artifact
            )

            candidates.extend(available)

        else:
            error = "unsupported_artifact_type"

        if error:
            failures.append({
                "artifact_id": aid,
                "reason": error,
            })

    candidates.sort(key=lambda c: (
        c["priority"],
        -c["words"],
        c["artifact_id"],
        c["representation"],
    ))

    selected = candidates[0] if candidates else None

    if selected is None:
        status = "unresolved"

    elif selected["representation"] in {
        "latex_abstract",
        "latex_introduction",
    }:
        status = "partial_text"

    elif selected["quality_flags"]:
        status = "text_requires_review"

    else:
        status = "fulltext_candidate"

    record = {
        **base_record,
        "status": status,
        "selected": selected,
        "alternatives": candidates[1:],
        "recovery_failures": failures,
    }

    registry.append(record)

    if status == "unresolved":
        unresolved.append(record)

assert len(registry) + len(excluded) == len(groups)

assert len({
    r["manuscript_id"] for r in registry
}) == len(registry)

write_jsonl(
    REGISTRY / "manuscripts-v1.jsonl",
    registry
)

write_jsonl(
    REGISTRY / "excluded-groups-v1.jsonl",
    excluded
)

write_jsonl(
    REGISTRY / "unresolved-manuscripts-v1.jsonl",
    unresolved
)

selected_records = [
    r["selected"]
    for r in registry
    if r["selected"] is not None
]

summary = {
    "version": VERSION,
    "bibliographic_groups": len(groups),
    "excluded_groups": len(excluded),
    "exclusion_reasons": dict(Counter(
        r["reason"] for r in excluded
    )),
    "analytical_population": len(registry),
    "coverage": dict(Counter(
        r["status"] for r in registry
    )),
    "selected_representations": dict(Counter(
        r["representation"]
        for r in selected_records
    )),
    "selected_words": sum(
        r["words"] for r in selected_records
    ),
    "selected_unique_texts": len({
        r["text_sha256"]
        for r in selected_records
    }),
    "quality_flags": dict(Counter(
        flag
        for r in selected_records
        for flag in r["quality_flags"]
    )),
    "chronology_sha256": sha256_file(CHRONOLOGY),
    "artifact_inventory_sha256": sha256_file(ARTIFACTS),
    "extracted_documents_sha256": sha256_file(DOCUMENTS),
    "pdf_registry_sha256": sha256_file(PDF_REGISTRY),
    "exclusion_ledger_sha256": sha256_file(EXCLUSIONS),
    "registry_sha256": sha256_file(
        REGISTRY / "manuscripts-v1.jsonl"
    ),
}

(REGISTRY / "manuscripts-v1-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))
