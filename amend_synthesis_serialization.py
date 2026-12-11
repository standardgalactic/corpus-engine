from pathlib import Path

path = Path("corpus_engine/hierarchical.py")
source = path.read_text()

if "import re\n" not in source:
    source = "import re\n" + source

start = source.index("    def synthesize(")

section = source[start:]

marker = "        prompt = FINAL_PROMPT.format("

assert marker in section

replacement = '''        # Remove internal digest enumeration before
        # presenting the material to the final summarizer.
        intermediate = re.sub(
            r"(?m)^\\\\[Digest \\\\d+\\\\][ \\\\t]*\\\\n?",
            "",
            intermediate,
        )

        prompt = FINAL_PROMPT.format('''

section = section.replace(
    marker,
    replacement,
    1,
)

source = source[:start] + section

source = source.replace(
    'version: str = "1.4-development"',
    'version: str = "1.5-development"',
)

compile(source, str(path), "exec")

path.write_text(source)

print("Removed digest enumeration from final synthesis.")
