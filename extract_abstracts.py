#!/usr/bin/env python3

import hashlib
import json
import re
from pathlib import Path

CORPUS = Path.home() / "flyxion-corpus"
OUTPUT = Path.home() / "corpus-engine/metadata/abstracts.jsonl"


def extract_braced(text, start):
    depth = 0

    for i in range(start, len(text)):
        if text[i] == "\\":
            continue

        if i > 0 and text[i - 1] == "\\":
            continue

        if text[i] == "{":
            depth += 1

        elif text[i] == "}":
            depth -= 1

            if depth == 0:
                return text[start + 1:i]

    return ""


def field(text, name):
    pattern = (
        r"\\" + name
        + r"\s*(?:\[[^\]]*\]\s*)?\{"
    )

    match = re.search(pattern, text)

    if not match:
        return ""

    return extract_braced(text, match.end() - 1)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


records = {}

for path in sorted(CORPUS.rglob("*.tex")):
    if ".git" in path.parts:
        continue

    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")

    # Remove ordinary LaTeX comments.
    text = re.sub(r"(?<!\\)%[^\n]*", "", text)

    # Handle concatenated manuscripts separately.
    documents = re.split(r"(?=\\documentclass\b)", text)

    for document in documents:
        title = normalize(field(document, "title"))
        author = normalize(field(document, "author"))
        date = normalize(field(document, "date"))

        if not title:
            continue

        match = re.search(
            r"\\begin\s*\{abstract\}(.*?)"
            r"\\end\s*\{abstract\}",
            document,
            re.S,
        )

        abstract = normalize(match.group(1)) if match else ""

        if not abstract:
            abstract = normalize(field(document, "abstract"))

        key = hashlib.sha256(
            (title + "\n" + abstract).encode()
        ).hexdigest()

        relative = str(path.relative_to(CORPUS))

        if key not in records:
            records[key] = {
                "id": key,
                "title": title,
                "abstract": abstract,
                "authors": [],
                "dates": [],
                "paths": [],
            }

        record = records[key]

        for value, name in [
            (author, "authors"),
            (date, "dates"),
            (relative, "paths"),
        ]:
            if value and value not in record[name]:
                record[name].append(value)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8") as out:
    for record in records.values():
        out.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

print("Distinct title/abstract pairs:", len(records))
print("With abstracts:", sum(
    bool(r["abstract"]) for r in records.values()
))
print("Title only:", sum(
    not r["abstract"] for r in records.values()
))
print("Distinct titles:", len({
    r["title"] for r in records.values()
}))
print("Output:", OUTPUT)
