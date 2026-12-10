import json
import re
from pathlib import Path
from pylatexenc.latex2text import LatexNodes2Text

source = Path("metadata/abstracts.jsonl")
destination = Path("metadata/abstracts-clean.jsonl")

converter = LatexNodes2Text(
    math_mode="verbatim"
)

def clean(text):
    text = re.sub(
        r"\\\\(?:\[[^\]]*\])?", " ", text
    )

    text = re.sub(
        r"\\(?:Large|LARGE|large|small|tiny|"
        r"huge|Huge|normalsize|bfseries|"
        r"itshape|noindent|centering)\b",
        "", text
    )

    text = re.sub(
        r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}",
        "", text
    )

    text = converter.latex_to_text(text)
    return re.sub(r"\s+", " ", text).strip()

count = 0

with source.open() as src, destination.open("w") as dst:
    for line in src:
        record = json.loads(line)

        record["title_clean"] = clean(record["title"])
        record["abstract_clean"] = clean(record["abstract"])

        dst.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

        count += 1

print(f"Cleaned {count} records")
print(destination)
