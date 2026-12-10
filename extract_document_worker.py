#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path

from extract_documents import (
    sha256,
    extract_document,
    remove_comments,
    VERBATIM_PATTERN,
    mask,
    PARSER_VERSION,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    data = args.source.read_bytes()

    if sha256(data) != args.sha256:
        raise RuntimeError("Source changed during extraction")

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

    documents = []

    for start, end in zip(
        boundaries,
        boundaries[1:],
    ):
        document = extract_document(
            source,
            [],
            args.sha256,
            start,
            end,
        )

        documents.append(document)

    result = {
        "file_sha256": args.sha256,
        "parser_version": PARSER_VERSION,
        "documents": documents,
    }

    temporary = args.output.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(result, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary.replace(args.output)


if __name__ == "__main__":
    main()
