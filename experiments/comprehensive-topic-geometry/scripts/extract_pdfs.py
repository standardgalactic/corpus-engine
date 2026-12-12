#!/usr/bin/env python3

import json
import hashlib
import subprocess
import re
import unicodedata

from pathlib import Path
from collections import Counter

BASE = Path("experiments/comprehensive-topic-geometry")
CACHE = BASE / "texts/pdf-cache"
REGISTRY = BASE / "registry"

CACHE.mkdir(parents=True, exist_ok=True)
REGISTRY.mkdir(parents=True, exist_ok=True)

INVENTORY = (
    Path.home()
    / "corpus-inventory/chronology/derived"
    / "unified-chronology-v5.jsonl"
)

VERSION = "pdf-fulltext-v1"

def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def save_json(path, record):
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(record, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )

    temp.replace(path)

def normalize(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00ad", "")
    text = text.replace("\x00", "")
    return text.strip()

def extract(record):

    digest = record["pdf_sha256"]

    text_path = CACHE / f"{digest}.txt"
    meta_path = CACHE / f"{digest}.json"

    if text_path.exists() and meta_path.exists():

        cached = json.loads(meta_path.read_text())

        if (
            cached.get("version") == VERSION
            and cached.get("pdf_sha256") == digest
            and cached.get("text_sha256")
                == sha256_file(text_path)
        ):
            return cached, True

    errors = []
    verified_path = None

    candidate_paths = list(record["paths"])

    for original in record["paths"]:
        relocated = (
            Path.home() / "research" / Path(original).name
        )
        if relocated.is_file():
            candidate_paths.append(str(relocated))

    for raw_path in dict.fromkeys(candidate_paths):

        path = Path(raw_path).expanduser()

        if not path.is_absolute():
            path = Path.home() / path

        if not path.is_file():
            errors.append({
                "path": str(path),
                "error": "missing_file",
            })
            continue

        try:
            observed = sha256_file(path)
        except OSError as exc:
            errors.append({
                "path": str(path),
                "error": str(exc),
            })
            continue

        if observed != digest:
            errors.append({
                "path": str(path),
                "error": "hash_mismatch",
                "observed_sha256": observed,
            })
            continue

        verified_path = path
        break

    result = {
        "version": VERSION,
        "artifact_id": record["artifact_id"],
        "pdf_sha256": digest,
        "title": record.get("title"),
        "pages": record.get("pages"),
        "verified_source_path": (
            str(verified_path)
            if verified_path else None
        ),
        "path_errors": errors,
    }

    if verified_path is None:
        result["status"] = "source_unavailable"
        return result, False

    try:
        process = subprocess.run(
            [
                "pdftotext",
                "-enc", "UTF-8",
                str(verified_path),
                "-"
            ],
            capture_output=True,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["status"] = "extraction_error"
        result["error"] = str(exc)
        return result, False

    if process.returncode != 0:
        result["status"] = "extraction_error"
        result["error"] = process.stderr.decode(
            "utf-8", errors="replace"
        )
        return result, False

    text = normalize(
        process.stdout.decode(
            "utf-8", errors="replace"
        )
    )

    words = re.findall(r"\w+", text)

    page_texts = text.split("\f")

    if page_texts and not page_texts[-1].strip():
        page_texts.pop()

    try:
        pages = int(record.get("pages") or 0)
    except (ValueError, TypeError):
        pages = 0

    word_count = len(words)

    if not text:
        status = "empty_text"
    elif word_count < 100:
        status = "short_text"
    else:
        status = "extracted"

    temp = text_path.with_suffix(".tmp")

    temp.write_text(text, encoding="utf-8")
    temp.replace(text_path)

    result.update({
        "status": status,
        "text_path": str(text_path),
        "text_sha256": sha256_file(text_path),
        "characters": len(text),
        "words": word_count,
        "extracted_page_segments": len(page_texts),
        "nonempty_page_segments": sum(
            bool(p.strip()) for p in page_texts
        ),
        "words_per_page": (
            word_count / pages if pages else None
        ),
        "replacement_characters": text.count("\ufffd"),
        "stderr": process.stderr.decode(
            "utf-8", errors="replace"
        ),
        "textual_completeness_verified": False,
    })

    save_json(meta_path, result)

    return result, False

pdfs = [
    r for r in map(json.loads, INVENTORY.open())
    if r["artifact_type"] == "pdf"
]

counts = Counter()
results = []
cache_hits = 0

print("PDF artifacts:", len(pdfs), flush=True)

for i, record in enumerate(pdfs, 1):

    result, cached = extract(record)

    results.append(result)
    counts[result["status"]] += 1
    cache_hits += int(cached)

    print(
        f"[{i}/{len(pdfs)}] "
        f"{result['status']} "
        f"{result.get('words', 0):,} words "
        f"{record.get('title') or '[Untitled]'}",
        flush=True
    )

output = REGISTRY / "pdf-text-registry.jsonl"

with output.open("w", encoding="utf-8") as f:
    for record in results:
        f.write(json.dumps(
            record, ensure_ascii=False
        ) + "\n")

summary = {
    "version": VERSION,
    "pdf_artifacts": len(pdfs),
    "counts": dict(counts),
    "cache_hits": cache_hits,
    "total_extracted_words": sum(
        r.get("words", 0) for r in results
    ),
    "total_extracted_characters": sum(
        r.get("characters", 0) for r in results
    ),
    "inventory_sha256": sha256_file(INVENTORY),
    "registry_sha256": sha256_file(output),
    "textual_completeness_verified": False,
}

save_json(
    REGISTRY / "pdf-extraction-summary.json",
    summary
)

print(json.dumps(summary, indent=2))
