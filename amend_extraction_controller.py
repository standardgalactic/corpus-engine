#!/usr/bin/env python3

from pathlib import Path

path = Path("extract_documents_resumable.py")
source = path.read_text(encoding="utf-8")

old = "    args = parser.parse_args()"

new = '''    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "inventory-v2",
        help="Destination directory for assembled extraction inventory",
    )

    args = parser.parse_args()'''

if source.count(old) != 1:
    raise RuntimeError(
        "Could not uniquely locate argument parsing."
    )

source = source.replace(old, new, 1)

old = '    output = ROOT / "inventory-v2"'
new = '    output = args.output.expanduser().resolve()'

if source.count(old) != 1:
    raise RuntimeError(
        "Could not uniquely locate output assignment."
    )

source = source.replace(old, new, 1)

compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print("Configurable extraction destination added.")
