#!/usr/bin/env python3

from pathlib import Path


path = Path("extract_documents.py")

source = path.read_text(encoding="utf-8")


def replace_once(source, old, new):

    if source.count(old) != 1:

        raise RuntimeError(
            f"Expected exactly one occurrence of:\n{old}"
        )

    return source.replace(old, new, 1)


# Remove the erroneous structural boundary.

source = replace_once(
    source,
    r'        r"\\bibliographystyle\s*\{[^{}]*\}|"'
    + "\n",
    "",
)


# Preserve word separation when removing the declaration.

old = (
    r'        r"\\bibliographystyle\s*\{[^{}]*\}",'
    + '\n        "",'
)

new = (
    r'        r"\\bibliographystyle\s*\{[^{}]*\}",'
    + '\n        " ",'
)

source = replace_once(source, old, new)


# Increment the parser version.

source = replace_once(
    source,
    'PARSER_VERSION = "1.1"',
    'PARSER_VERSION = "1.2"',
)


compile(source, str(path), "exec")

temporary = path.with_suffix(".py.tmp")

temporary.write_text(
    source,
    encoding="utf-8",
)

temporary.replace(path)

print("Updated extraction parser to version 1.2.")
