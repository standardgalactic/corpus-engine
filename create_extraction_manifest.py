#!/usr/bin/env python3

import hashlib
import importlib.metadata
import json
import subprocess
import sys

from pathlib import Path


ENGINE = Path(__file__).resolve().parent
CORPUS = Path.home() / "flyxion-corpus"

ROOT = (
    ENGINE
    / "experiments"
    / "representational-sufficiency"
    / "inventory-v2"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def git_command(directory, *args):
    result = subprocess.run(
        ["git", "-C", str(directory), *args],
        capture_output=True,
        text=True,
        check=True,
    )

    return result.stdout.strip()


def describe_file(path):
    result = {
        "path": str(path.relative_to(ENGINE)),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }

    if path.suffix == ".jsonl":
        with path.open("rb") as stream:
            result["records"] = sum(
                bool(line.strip())
                for line in stream
            )

    return result


audit = json.loads(
    (ROOT / "eligibility-audit.json").read_text()
)


scripts = [
    "extract_documents.py",
    "extract_document_worker.py",
    "extract_documents_resumable.py",
]


artifacts = [
    "documents.jsonl",
    "eligible-documents.jsonl",
    "extraction-errors.jsonl",
    "eligibility-audit.json",
]


corpus_inventory = []

for path in sorted(CORPUS.rglob("*.tex")):

    relative = path.relative_to(CORPUS)

    if ".git" in relative.parts:
        continue

    corpus_inventory.append({
        "path": relative.as_posix(),
        "sha256": sha256_file(path),
    })


inventory_bytes = json.dumps(
    corpus_inventory,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
).encode("utf-8")


inventory_path = ROOT / "source-inventory.json"

inventory_path.write_text(
    json.dumps(
        corpus_inventory,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)


manifest = {
    "manifest_version": "1.0",
    "experiment": "representational-sufficiency",
    "status": "preconfirmatory",

    "source_corpus": {
        "repository": "standardgalactic/flyxion-corpus",
        "git_commit": git_command(
            CORPUS, "rev-parse", "HEAD"
        ),
        "working_tree_clean": not bool(
            git_command(CORPUS, "status", "--porcelain")
        ),
        "source_file_instances": len(corpus_inventory),
        "distinct_source_contents": len({
            record["sha256"]
            for record in corpus_inventory
        }),
        "inventory_sha256": hashlib.sha256(
            inventory_bytes
        ).hexdigest(),
        "inventory_artifact": describe_file(
            inventory_path
        ),
    },

    "parser": {
        "version": audit["parser_version"],
        "fingerprint": audit["parser_fingerprint"],
        "scripts": [
            describe_file(ENGINE / name)
            for name in scripts
        ],
    },

    "environment": {
        "python": sys.version,
        "pylatexenc": importlib.metadata.version(
            "pylatexenc"
        ),
    },

    "execution": {
        "workers": 4,
        "timeout_seconds": 30,
        "command": (
            "python3 -u extract_documents_resumable.py "
            "--workers 4 --timeout 30"
        ),
    },

    "artifacts": [
        describe_file(ROOT / name)
        for name in artifacts
    ],

    "extraction_audit": audit,

    "family_identification_verified": False,
    "confirmatory_sample_selected": False,
}


output = ROOT / "extraction-manifest.json"

output.write_text(
    json.dumps(
        manifest,
        ensure_ascii=False,
        indent=2,
    ) + "\n",
    encoding="utf-8",
)

print(json.dumps(manifest, indent=2))


if (
    manifest["source_corpus"]["distinct_source_contents"]
    != audit["distinct_source_files"]
):
    print(
        "\nWARNING: Current corpus inventory differs "
        "from the extraction audit."
    )

if not manifest["source_corpus"]["working_tree_clean"]:
    print(
        "\nWARNING: Corpus working tree contains "
        "uncommitted changes."
    )
