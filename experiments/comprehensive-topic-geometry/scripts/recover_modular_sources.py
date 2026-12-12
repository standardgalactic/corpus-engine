#!/usr/bin/env python3

import json
import re
import hashlib
import unicodedata

from pathlib import Path
from collections import Counter
from pylatexenc.latex2text import LatexNodes2Text

HOME = Path.home()
CORPUS = HOME / "flyxion-corpus"
BASE = Path("experiments/comprehensive-topic-geometry")
REG = BASE / "registry"

LATEX = BASE / "texts/expanded-latex"
TEXT = BASE / "texts/expanded-plaintext"

for p in (LATEX, TEXT):
    p.mkdir(parents=True, exist_ok=True)

def load(path):
    return list(map(json.loads, path.open()))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def cache(directory, text, suffix):
    data = text.encode("utf-8")
    digest = sha(data)
    path = directory / f"{digest}.{suffix}"
    if not path.exists():
        path.write_bytes(data)
    assert sha(path.read_bytes()) == digest
    return str(path), digest

dependency = re.compile(
    r"\\(?:input|include)\s*\{([^{}]+)\}"
)

converter = LatexNodes2Text(math_mode="text")

def expand(path, root, manifest, missing, stack=()):
    path = path.resolve()

    if path in stack:
        missing.append({
            "dependency": str(path),
            "reason": "circular_dependency",
        })
        return "\n"

    data = path.read_bytes()

    manifest[str(path)] = {
        "sha256": sha(data),
        "bytes": len(data),
    }

    text = re.sub(
        r"(?<!\\)%[^\n]*", "",
        data.decode("utf-8", errors="replace")
    )

    def substitute(match):
        name = Path(match.group(1).strip())

        if not name.suffix:
            name = name.with_suffix(".tex")

        for candidate in (
            path.parent / name,
            root / name,
        ):
            if candidate.is_file():
                return "\n" + expand(
                    candidate, root, manifest,
                    missing, stack + (path,)
                ) + "\n"

        missing.append({
            "parent": str(path),
            "dependency": str(name),
            "reason": "unresolved_dependency",
        })
        return "\n"

    return dependency.sub(substitute, text)

artifacts = {
    r["artifact_id"]: r
    for r in load(
        HOME / "corpus-inventory/chronology/derived"
        / "unified-chronology-v5.jsonl"
    )
}

documents = {
    r["id"]: r
    for r in load(Path(
        "experiments/representational-sufficiency/"
        "inventory-v4/documents.jsonl"
    ))
}

queue = [
    r for r in load(REG / "manuscripts-v1.jsonl")
    if r["status"] != "fulltext_candidate"
]

def recover(group, artifact, doc):

    result = {
        "version": "modular-recovery-v1",
        "manuscript_id": group["manuscript_id"],
        "title": group["title"],
        "artifact_id": artifact["artifact_id"],
        "document_id": doc["id"],
        "exact_compilation_verified": False,
        "historical_dependency_versions_verified": False,
    }

    expected = artifact.get("file_sha256") or doc["file_sha256"]

    candidates = []

    for raw in artifact.get("paths", []) + doc.get("paths", []):
        p = Path(raw).expanduser()

        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(CORPUS / p)
            candidates.append(HOME / p)

            if p.parts[:2] in (
                ("imports", "local"),
                ("sources", "standardgalactic"),
            ):
                candidates.append(HOME.joinpath(*p.parts[2:]))

    candidates = sorted(
        set(candidates),
        key=lambda p: (
            not p.is_relative_to(CORPUS),
            "cache" in p.parts,
            str(p),
        )
    )

    master = next(
        (
            p for p in candidates
            if p.is_file()
            and sha(p.read_bytes()) == expected
        ),
        None
    )

    if master is None:
        return {
            **result,
            "status": "master_unavailable",
            "searched_paths": list(map(str, candidates)),
        }

    manifest = {}
    missing = []

    expanded = expand(
        master, master.parent, manifest, missing
    )

    latex_path, latex_hash = cache(
        LATEX, expanded, "tex"
    )

    body = re.search(
        r"\\begin\s*\{document\}(.*?)"
        r"\\end\s*\{document\}",
        expanded, re.S
    )

    text = converter.latex_to_text(
        body.group(1) if body else expanded
    )

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\x00", "").replace("\u00ad", "")
    text = text.strip()

    text_path, text_hash = cache(TEXT, text, "txt")

    words = len(re.findall(r"\w+", text))
    flags = []

    if missing:
        flags.append("unresolved_dependencies")

    if body is None:
        flags.append("missing_document_environment")

    if words < 100:
        flags.append("short_expanded_text")

    status = (
        "partial_dependency_resolution" if missing
        else "short_text" if words < 100
        else "complete_dependency_resolution"
    )

    return {
        **result,
        "status": status,
        "master_path": str(master),
        "master_sha256": expected,
        "historical_master_hash_match": True,
        "dependency_manifest": manifest,
        "dependency_count": len(manifest) - 1,
        "missing_dependencies": missing,
        "expanded_latex_path": latex_path,
        "expanded_latex_sha256": latex_hash,
        "text_path": text_path,
        "text_sha256": text_hash,
        "words": words,
        "quality_flags": flags,
        "textual_completeness_verified": False,
    }

results = []

output = REG / "modular-recovery-v1.jsonl"
temporary = output.with_suffix(".tmp")

with temporary.open("w", encoding="utf-8") as out:

    for i, group in enumerate(queue, 1):

        print(
            f"[{i}/{len(queue)}] {group['title']}",
            flush=True
        )

        for aid in group["artifact_ids"]:

            artifact = artifacts[aid]

            if artifact["artifact_type"] != "latex_document":
                continue

            doc = documents.get(artifact.get("document_id"))

            if doc is None:
                continue

            try:
                r = recover(group, artifact, doc)

            except Exception as exc:
                r = {
                    "manuscript_id": group["manuscript_id"],
                    "artifact_id": aid,
                    "title": group["title"],
                    "status": "recovery_error",
                    "error": repr(exc),
                }

            results.append(r)

            out.write(json.dumps(r, ensure_ascii=True) + "\n")
            out.flush()

            print(
                " ", r["status"],
                r.get("words", 0), "words",
                r.get("dependency_count", 0), "dependencies",
                r.get("error", ""),
                flush=True
            )

temporary.replace(output)

summary = {
    "groups_queued": len(queue),
    "source_artifacts_examined": len(results),
    "recovery_status": dict(Counter(
        r["status"] for r in results
    )),
    "groups_with_unflagged_recovered_text": len({
        r["manuscript_id"]
        for r in results
        if r["status"] == "complete_dependency_resolution"
        and not r.get("quality_flags")
    }),
    "total_recovered_words": sum(
        r.get("words", 0) for r in results
    ),
}

(REG / "modular-recovery-v1-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))
