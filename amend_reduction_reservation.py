from pathlib import Path

path = Path("corpus_engine/hierarchical.py")
source = path.read_text()

old = "    reduce_output_tokens: int = 1024"

new = """    reduce_output_tokens: int = 1024
    reduce_reserved_tokens: int = 3072"""

assert old in source
source = source.replace(old, new, 1)

start = source.index("    def reduction_groups(")
end = source.index("    def consolidate_group(", start)

section = source[start:end]

assert section.count(
    "self.config.reduce_output_tokens"
) == 2

section = section.replace(
    "self.config.reduce_output_tokens",
    "self.config.reduce_reserved_tokens",
)

source = (
    source[:start]
    + section
    + source[end:]
)

source = source.replace(
    'version: str = "1.2-development"',
    'version: str = "1.3-development"',
)

path.write_text(source)

print("Installed independent reduction context reservation.")
