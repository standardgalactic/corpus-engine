#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
import unicodedata

from collections import Counter
from pathlib import Path

from pylatexenc.latex2text import LatexNodes2Text


ENGINE = Path(__file__).resolve().parent
CORPUS = Path.home() / "flyxion-corpus"

OUTPUT = (
    ENGINE
    / "experiments"
    / "representational-sufficiency"
    / "inventory-v1"
)

PARSER_VERSION = "1.1"

CONVERTER = LatexNodes2Text(math_mode="verbatim")

SECTION_PATTERN = re.compile(
    r"\\(part|chapter|section|subsection|subsubsection)"
    r"\*?\s*(?:\[[^\]]*\]\s*)?\{"
)

LEVELS = {
    "part": 0,
    "chapter": 1,
    "section": 2,
    "subsection": 3,
    "subsubsection": 4,
}

VERBATIM_PATTERN = re.compile(
    r"\\begin\{(verbatim\*?|lstlisting|minted)\}"
    r".*?\\end\{\1\}",
    re.S,
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def mask(match):
    return "".join(
        "\n" if char == "\n" else " "
        for char in match.group()
    )


def remove_comments(text):
    return re.sub(
        r"(?<!\\)(?:\\\\)*%[^\n]*",
        mask,
        text,
    )


def clean(text):
    # Bibliography styles are typesetting infrastructure,
    # not substantive document content.
    text = re.sub(
        r"\\bibliographystyle\s*\{[^{}]*\}",
        "",
        text,
    )

    try:
        result = CONVERTER.latex_to_text(text)
    except Exception:
        result = text

    return re.sub(r"\s+", " ", result).strip()


def balanced_argument(text, start):
    depth = 1
    index = start

    while index < len(text):
        char = text[index]

        if char == "\\":
            index += 2
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1

            if depth == 0:
                return text[start:index], index + 1

        index += 1

    return None, start


def command_argument(text, command):
    pattern = (
        r"\\"
        + re.escape(command)
        + r"\s*(?:\[[^\]]*\]\s*)?\{"
    )

    match = re.search(pattern, text)

    if not match:
        return ""

    value, _ = balanced_argument(text, match.end())

    return value or ""


def extract_abstract(text):
    match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        text,
        re.S,
    )

    if match:
        return match.group(1)

    return command_argument(text, "abstract")


def line_number(text, offset):
    return text.count("\n", 0, offset) + 1


def normalized_title(title):
    title = unicodedata.normalize("NFKC", title)
    title = title.casefold()

    return re.sub(r"\W+", " ", title).strip()


def section_role(heading):
    heading = normalized_title(heading)

    if re.match(r"^introduction\b", heading):
        return "introduction"

    if re.match(
        r"^(conclusion|conclusions|concluding remarks)\b",
        heading,
    ):
        return "conclusion"

    if re.match(
        r"^(references|bibliography|works cited)\b",
        heading,
    ):
        return "bibliography"

    if re.match(r"^(appendix|appendices)\b", heading):
        return "appendix"

    if re.match(r"^acknowledg", heading):
        return "acknowledgements"

    return "body"


def extract_sections(body, source, offset):
    events = []

    for match in SECTION_PATTERN.finditer(body):
        heading, end = balanced_argument(
            body,
            match.end(),
        )

        if heading is None:
            continue

        events.append({
            "start": match.start(),
            "end": end,
            "command": match.group(1),
            "heading": clean(heading),
            "level": LEVELS[match.group(1)],
        })

    for match in re.finditer(
        r"\\appendix\b|"
        r"\\begin\{thebibliography\}|"
        r"\\bibliographystyle\s*\{[^{}]*\}|"
        r"\\bibliography\s*\{|"
        r"\\printbibliography\b",
        body,
    ):
        is_appendix = match.group().startswith(
            "\\appendix"
        )

        events.append({
            "start": match.start(),
            "end": match.end(),
            "command": "boundary",
            "heading": (
                "Appendix"
                if is_appendix
                else "Bibliography"
            ),
            "level": -1,
        })

    events.sort(key=lambda event: event["start"])

    sections = []
    hierarchy = []
    appendix_mode = False
    bibliography_mode = False

    for index, event in enumerate(events):

        end = (
            events[index + 1]["start"]
            if index + 1 < len(events)
            else len(body)
        )

        heading = event["heading"]
        role = section_role(heading)
        level = event["level"]

        if role == "appendix":
            appendix_mode = True
            bibliography_mode = False

        if role == "bibliography":
            bibliography_mode = True

        while hierarchy and hierarchy[-1][0] >= level:
            hierarchy.pop()

        if bibliography_mode:
            role = "bibliography"
        elif appendix_mode:
            role = "appendix"
        elif role == "body" and hierarchy:
            inherited = hierarchy[-1][2]

            if inherited in {
                "introduction",
                "conclusion",
                "acknowledgements",
            }:
                role = inherited

        hierarchy.append((level, heading, role))

        raw = body[event["end"]:end]

        sections.append({
            "heading": heading,
            "command": event["command"],
            "level": level,
            "role": role,
            "hierarchy": [
                item[1] for item in hierarchy
            ],
            "start_line": line_number(
                source,
                offset + event["start"],
            ),
            "end_line": line_number(
                source,
                offset + max(event["start"], end - 1),
            ),
            "latex": raw,
            "text": clean(raw),
        })

    return sections


def extract_document(source, paths, file_hash, start, end):
    original = source[start:end]

    masked = VERBATIM_PATTERN.sub(mask, original)
    text = remove_comments(masked)

    title = clean(command_argument(text, "title"))
    author = clean(command_argument(text, "author"))
    date = clean(command_argument(text, "date"))

    abstract_latex = extract_abstract(text)
    abstract = clean(abstract_latex)

    begin = re.search(
        r"\\begin\{document\}",
        text,
    )

    finish = re.search(
        r"\\end\{document\}",
        text,
    )

    body_start = begin.end() if begin else 0
    body_end = finish.start() if finish else len(text)

    body = text[body_start:body_end]

    dependencies = re.findall(
        r"\\(?:input|include|subfile)\s*\{([^{}]+)\}",
        text,
    )

    sections = extract_sections(
        body,
        source,
        start + body_start,
    )

    introduction = "\n\n".join(
        section["text"]
        for section in sections
        if section["role"] == "introduction"
        and section["text"]
    )

    conclusion = "\n\n".join(
        section["text"]
        for section in sections
        if section["role"] == "conclusion"
        and section["text"]
    )

    substantive_body = "\n\n".join(
        section["text"]
        for section in sections
        if section["role"] == "body"
        and section["text"]
    )

    document_hash = sha256(original.encode("utf-8"))

    # This is a provisional grouping key, not a
    # verified manuscript-family identifier.

    title_key = normalized_title(title)

    provisional_family = (
        sha256(title_key.encode("utf-8"))
        if title_key
        else document_hash
    )

    reasons = []

    if not title:
        reasons.append("missing_title")

    if not abstract:
        reasons.append("missing_abstract")

    if not begin or not finish:
        reasons.append("incomplete_document_environment")

    if not introduction:
        reasons.append("missing_identifiable_introduction")

    if not conclusion:
        reasons.append("missing_identifiable_conclusion")

    if not substantive_body:
        reasons.append("missing_substantive_body")

    if dependencies:
        reasons.append("unexpanded_external_dependencies")

    return {
        "id": document_hash,
        "file_sha256": file_hash,
        "provisional_family_id": provisional_family,
        "family_status": "unverified_title_grouping",
        "paths": paths,
        "source_start_line": line_number(source, start),
        "source_end_line": line_number(
            source,
            max(start, end - 1),
        ),
        "title": title,
        "author": author,
        "date": date,
        "abstract": abstract,
        "abstract_latex": abstract_latex,
        "introduction": introduction,
        "conclusion": conclusion,
        "body": substantive_body,
        "document_text": clean(body),
        "document_latex": original,
        "sections": sections,
        "external_dependencies": dependencies,
        "word_counts": {
            "abstract": len(abstract.split()),
            "introduction": len(introduction.split()),
            "conclusion": len(conclusion.split()),
            "body": len(substantive_body.split()),
        },
        "structurally_eligible": not reasons,
        "exclusion_reasons": reasons,
        "parser_version": PARSER_VERSION,
    }


def inventory(corpus):
    records = {}

    for path in sorted(corpus.rglob("*.tex")):

        if ".git" in path.parts or not path.is_file():
            continue

        try:
            data = path.read_bytes()
        except OSError as error:
            print(f"READ ERROR: {path}: {error}")
            continue

        digest = sha256(data)
        relative = str(path.relative_to(corpus))

        if digest not in records:
            records[digest] = {
                "path": path,
                "paths": [],
            }

        records[digest]["paths"].append(relative)

    return records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        type=Path,
        default=CORPUS,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if not args.corpus.is_dir():
        raise RuntimeError(
            f"Corpus not found: {args.corpus}"
        )

    args.output.mkdir(parents=True, exist_ok=True)

    files = inventory(args.corpus)

    print(f"Distinct source files: {len(files):,}")

    documents = {}
    errors = []
    processed = 0

    for file_hash, record in files.items():

        if args.limit and processed >= args.limit:
            break

        processed += 1

        try:
            data = record["path"].read_bytes()

            if sha256(data) != file_hash:
                raise RuntimeError(
                    "Source changed during extraction"
                )

            source = data.decode("utf-8")

            masked = remove_comments(
                VERBATIM_PATTERN.sub(mask, source)
            )

            boundaries = [
                match.start()
                for match in re.finditer(
                    r"\\documentclass\b",
                    masked,
                )
            ]

            if not boundaries:
                boundaries = [0]

            boundaries.append(len(source))

            for start, end in zip(
                boundaries,
                boundaries[1:],
            ):
                document = extract_document(
                    source,
                    record["paths"],
                    file_hash,
                    start,
                    end,
                )

                identifier = document["id"]

                if identifier in documents:
                    previous = documents[identifier]

                    previous["paths"] = sorted(set(
                        previous["paths"]
                        + document["paths"]
                    ))
                else:
                    documents[identifier] = document

        except Exception as error:
            errors.append({
                "paths": record["paths"],
                "error": str(error),
            })

        if processed % 100 == 0:
            print(
                f"Processed {processed:,} source files",
                flush=True,
            )

    records = list(documents.values())

    abstracted = [
        record for record in records
        if record["abstract"]
    ]

    eligible = [
        record for record in records
        if record["structurally_eligible"]
    ]

    reasons = Counter(
        reason
        for record in records
        for reason in record["exclusion_reasons"]
    )

    abstracted_reasons = Counter(
        reason
        for record in abstracted
        for reason in record["exclusion_reasons"]
    )

    summary = {
        "parser_version": PARSER_VERSION,
        "partial_run": processed < len(files),
        "distinct_source_files": len(files),
        "processed_source_files": processed,
        "extracted_document_records": len(records),
        "abstract_bearing_records": len(abstracted),
        "structurally_eligible_records": len(eligible),
        "provisional_eligible_families": len({
            record["provisional_family_id"]
            for record in eligible
        }),
        "exclusion_reasons_all": dict(reasons),
        "exclusion_reasons_abstracted": dict(
            abstracted_reasons
        ),
        "extraction_errors": len(errors),
        "family_identification_verified": False,
        "confirmatory_sample_selected": False,
    }

    for filename, collection in [
        ("documents.jsonl", records),
        ("eligible-documents.jsonl", eligible),
        ("extraction-errors.jsonl", errors),
    ]:
        destination = args.output / filename

        with destination.open(
            "w",
            encoding="utf-8",
        ) as stream:
            for record in collection:
                stream.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

    report = json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )

    (args.output / "eligibility-audit.json").write_text(
        report + "\n",
        encoding="utf-8",
    )

    print()
    print(report)
    print()
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
