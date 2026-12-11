#!/usr/bin/env python3

from pathlib import Path

path = Path("extract_documents.py")
source = path.read_text(encoding="utf-8")


def replace_once(old, new):

    global source

    count = source.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, found {count}:\n"
            f"{old}"
        )

    source = source.replace(old, new, 1)


# Remove bibliography-style declarations before
# converting LaTeX into analytical text.

replace_once(
    '''def clean(text):
    try:
''',
    '''def clean(text):
    # Bibliography styles are typesetting infrastructure,
    # not substantive document content.
    text = re.sub(
        r"\\\\bibliographystyle\\s*\\{[^{}]*\\}",
        "",
        text,
    )

    try:
'''
)


# Recognize bibliography-style declarations as
# boundaries before bibliography insertion.

replace_once(
    r'        r"\\bibliography\s*\{|"' + "\n",
    r'        r"\\bibliographystyle\s*\{[^{}]*\}|"'
    + "\n"
    + r'        r"\\bibliography\s*\{|"'
    + "\n"
)


# Allow an explicit appendix to follow a bibliography.

replace_once(
    '''        if role == "appendix":
            appendix_mode = True
''',
    '''        if role == "appendix":
            appendix_mode = True
            bibliography_mode = False
'''
)


# Increment the parser version.

replace_once(
    'PARSER_VERSION = "1.0"',
    'PARSER_VERSION = "1.1"'
)


# Verify Python syntax before writing.

compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print("Parser amended successfully.")
print("Parser version: 1.1")
