from pathlib import Path

path = Path("generate_hierarchical_representations.py")
source = path.read_text()

old = '''    attempts = []
    candidates = []'''

new = '''    attempts = []
    candidates = []
    attempted_targets = set()'''

assert old in source
source = source.replace(old, new, 1)

old = '''        target = (
            f"Approximately {requested} tokens. "'''

new = '''        if requested in attempted_targets:
            break

        attempted_targets.add(requested)

        target = (
            f"Approximately {requested} tokens. "'''

assert old in source
source = source.replace(old, new, 1)

compile(source, str(path), "exec")

path.write_text(source)

print("Installed matching progress guard.")
