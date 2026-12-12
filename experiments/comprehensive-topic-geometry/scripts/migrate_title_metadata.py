#!/usr/bin/env python3

import json
import hashlib
import re
import unicodedata
from pathlib import Path
from collections import Counter

HOME = Path.home()

ENGINE = HOME / "corpus-engine"
INVENTORY = HOME / "corpus-inventory"

BASE = ENGINE / "experiments/comprehensive-topic-geometry"
REG = BASE / "registry"

CHRON = INVENTORY / "chronology"
ART = CHRON / "artifacts"
DER = CHRON / "derived"

REVIEW = REG / "title-review"

PROPOSED = REVIEW / "proposed-title-corrections.jsonl"
PERMANENT = ART / "authorial-title-corrections.jsonl"
RELATIONSHIPS = ART / "authorial-manuscript-relationships.jsonl"
EXCLUSIONS = REG / "analytical-exclusions.jsonl"

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

OUTPUT = RUN / "corrected-metadata-v1"

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)

def write_jsonl(path, rows):
    write_text(
        path,
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in rows
        )
    )

def write_json(path, data):
    write_text(
        path,
        json.dumps(
            data, ensure_ascii=False, indent=2
        ) + "\n"
    )

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def normalize(s):
    return " ".join(
        unicodedata.normalize("NFKC", s or "").split()
    )

def title_key(s):
    return " ".join(
        re.findall(r"\w+", normalize(s).casefold())
    )

def latest(directory, stem):
    candidates = []

    for path in directory.glob(f"{stem}-v*.jsonl"):
        m = re.fullmatch(
            re.escape(stem) + r"-v(\d+)\.jsonl",
            path.name
        )
        if m:
            candidates.append((int(m.group(1)), path))

    if not candidates:
        raise FileNotFoundError(
            f"No versioned registry: {directory}/{stem}"
        )

    return max(candidates)[1]

def next_version(path):
    m = re.search(r"-v(\d+)\.jsonl$", path.name)
    version = int(m.group(1)) + 1

    return path.with_name(
        path.name[:m.start()] + f"-v{version}.jsonl"
    )

if OUTPUT.exists():
    raise SystemExit(
        f"Migration output already exists: {OUTPUT}\n"
        "Inspect the previous migration before rerunning."
    )

sources = {
    "authorial": latest(
        ART, "authorial-document-registry"
    ),
    "provenance": latest(
        ART, "manuscript-provenance"
    ),
    "artifacts": latest(
        DER, "unified-chronology"
    ),
    "chronology": latest(
        DER, "augmented-chronology"
    ),
    "manuscripts": latest(
        REG, "manuscripts"
    ),
}

print("Input registries:")

for name, path in sources.items():
    print(f"  {name}: {path}")

proposed = read_jsonl(PROPOSED)

existing = (
    read_jsonl(PERMANENT)
    if PERMANENT.exists() else []
)

corrections = {}

for entry in existing + proposed:
    old = entry.get(
        "original_title",
        entry.get("previous_title")
    )
    new = entry.get("corrected_title")

    if old and new:
        corrections[normalize(old)] = new

# Normalize the remaining clean uppercase variant.
corrections["THE INCOHERENCE"] = "The Incoherence"

changes = Counter()

TITLE_FIELDS = {
    "title",
    "display_title",
    "canonical_title",
}

def repair_record(record, layer):

    record = dict(record)

    for field in TITLE_FIELDS:

        value = record.get(field)

        if not isinstance(value, str):
            continue

        new = corrections.get(normalize(value))

        if new and new != value:

            if field == "title":
                record.setdefault(
                    "previous_title", value
                )
                record["title_correction_applied"] = True

            record[field] = new
            changes[layer] += 1

    if "normalized_title" in record and "title" in record:
        record["normalized_title"] = title_key(
            record["title"]
        )

    # Retain original title variants as provenance.
    # Do not recursively replace arbitrary strings.

    return record

data = {
    layer: [
        repair_record(r, layer)
        for r in read_jsonl(path)
    ]
    for layer, path in sources.items()
}

relationships = read_jsonl(RELATIONSHIPS)

exclusions = (
    read_jsonl(EXCLUSIONS)
    if EXCLUSIONS.exists() else []
)

excluded_artifacts = {
    r["artifact_id"]
    for r in exclusions
    if r.get("decision") == "exclude_from_topic_geometry"
    and r.get("artifact_id")
}

bibliography_exclusions = {
    r["artifact_id"]
    for r in exclusions
    if r.get("exclude_from_chronological_bibliography")
    and r.get("artifact_id")
}

# Resolve the anthology by title as well, since the
# remembered spelling may differ from the registry.

anthologies = [
    r for r in data["manuscripts"]
    if normalize(r.get("title")).casefold()
    in {"octoplect", "octoplexis"}
]

assert len(anthologies) == 1, (
    "Expected one Facebook anthology; found:",
    [(r["manuscript_id"], r["title"])
     for r in anthologies]
)

anthology = anthologies[0]

for aid in anthology["artifact_ids"]:
    excluded_artifacts.add(aid)
    bibliography_exclusions.add(aid)

    entry = {
        "artifact_id": aid,
        "manuscript_id": anthology["manuscript_id"],
        "title": anthology["title"],
        "decision": "exclude_from_topic_geometry",
        "reason": "social_media_anthology",
        "description": "Anthology of Facebook posts from 2023",
        "exclude_from_chronological_bibliography": True,
        "preserve_in_authorial_inventory": True,
        "preserve_extracted_text": True,
        "preserve_embeddings": True,
        "authorial_confirmation": True,
    }

    if entry not in exclusions:
        exclusions.append(entry)

by_id = {
    r["manuscript_id"]: r
    for r in data["manuscripts"]
}

alternative_ids = set()
alternative_artifacts = set()
display_titles = {}

for relation in relationships:

    if relation["decision"] == "retain_both":

        earlier = relation["earlier_manuscript_id"]
        later = relation["later_manuscript_id"]

        assert earlier in by_id
        assert later in by_id

        by_id[earlier]["revision_relationship"] = (
            "earlier_substantive_revision"
        )

        by_id[later]["revision_relationship"] = (
            "later_substantive_revision"
        )

        by_id[earlier]["related_manuscript_id"] = later
        by_id[later]["related_manuscript_id"] = earlier

        display_titles[earlier] = (
            relation["earlier_display_title"]
        )
        display_titles[later] = (
            relation["later_display_title"]
        )

    elif relation["decision"] == (
        "consolidate_analytical_identity"
    ):

        retained = relation["retained_manuscript_id"]
        alternative = relation["alternative_manuscript_id"]

        assert retained in by_id
        assert alternative in by_id

        primary = by_id[retained]
        secondary = by_id[alternative]

        alternative_ids.add(alternative)
        alternative_artifacts.update(
            secondary["artifact_ids"]
        )

        primary.setdefault(
            "alternative_representations", []
        ).append({
            "manuscript_id": alternative,
            "artifact_ids": secondary["artifact_ids"],
            "selected": secondary.get("selected"),
            "relationship": relation["relationship"],
            "exact_compilation_verified": False,
        })

        primary["associated_artifact_ids"] = sorted(
            set(primary["artifact_ids"])
            | set(secondary["artifact_ids"])
        )

        # The original artifact_ids field remains intact
        # because the existing manuscript ID derives
        # from those identifiers.

def exclusion_reason(r):

    if r["manuscript_id"] in alternative_ids:
        return "alternative_representation"

    if excluded_artifacts.intersection(r["artifact_ids"]):
        return "analytical_exclusion"

    return None

active = []
inactive = []

for r in data["manuscripts"]:

    mid = r["manuscript_id"]

    r["display_title"] = display_titles.get(
        mid, r["title"]
    )

    reason = exclusion_reason(r)

    if reason:
        inactive.append({
            **r,
            "analytical_exclusion_reason": reason,
        })
    else:
        active.append(r)

active_ids = {
    r["manuscript_id"] for r in active
}

active_by_id = {
    r["manuscript_id"]: r for r in active
}

# Correct chronology display titles without collapsing
# the two substantive revisions of The Incoherence.

display_by_artifact = {}

for mid, display in display_titles.items():
    for aid in by_id[mid]["artifact_ids"]:
        display_by_artifact[aid] = display

bibliography = []

for r in data["chronology"]:

    aids = set(r.get("artifact_ids", []))

    if aids & bibliography_exclusions:
        r["bibliography_excluded"] = True
        continue

    if aids and aids <= alternative_artifacts:
        r["bibliography_excluded"] = True
        r["bibliography_exclusion_reason"] = (
            "alternative_representation"
        )
        continue

    flags = r.get("structural_review_flags", [])

    if "parameterized_title" in flags:
        continue

    labels = {
        display_by_artifact[aid]
        for aid in aids
        if aid in display_by_artifact
    }

    if len(labels) == 1:
        r["display_title"] = labels.pop()

    bibliography.append(r)

bibliography.sort(
    key=lambda r: (
        r.get("chronological_start") or "9999",
        r.get("title") or ""
    )
)

# Preserve the original embedding experiment.

matrix = RUN / "manuscript-embeddings.npz"
index_path = RUN / "manuscript-index.json"

matrix_hash = sha256(matrix)
index_hash = sha256(index_path)

assert matrix_hash == (
    "4b91b91e327d5fe9abe6efab26e8c364b"
    "50a28d2e42dc39596abdb7b0df85ebd"
)

assert index_hash == (
    "606dd1597ff1d0ffb61d6384ead1ac66e"
    "eb6c6fa788d3a092daba575e49a15d5"
)

original_index = json.loads(
    index_path.read_text(encoding="utf-8")
)

corrected_index = []
inactive_index = []

for original in original_index:

    r = dict(original)
    mid = r["manuscript_id"]

    assert mid in by_id, mid

    canonical = by_id[mid]

    r["title"] = canonical["title"]
    r["display_title"] = canonical["display_title"]

    # Do not renumber matrix_row or passage intervals.
    # They refer to the immutable original arrays.

    if mid in active_ids:
        corrected_index.append(r)
    else:
        r["analytical_exclusion_reason"] = (
            exclusion_reason(canonical)
        )
        inactive_index.append(r)

assert len(corrected_index) + len(inactive_index) == (
    len(original_index)
)

# Ensure numerical addressing has not changed.

original_by_id = {
    r["manuscript_id"]: r for r in original_index
}

for r in corrected_index + inactive_index:

    old = original_by_id[r["manuscript_id"]]

    for field in (
        "matrix_row",
        "chunk_start",
        "chunk_end",
        "text_sha256",
    ):
        assert r.get(field) == old.get(field), field

# Prepare versioned outputs.

destinations = {
    layer: next_version(path)
    for layer, path in sources.items()
}

for path in destinations.values():
    assert not path.exists(), path

summary = {
    "migration_version": "corrected-metadata-v1",
    "original_run_identity": (
        "a57dfb4a3a9844914ac0e6d2c99f414f"
        "758bcacd43f459e5bdb3424ada1927bd"
    ),
    "input_registries": {
        layer: {
            "path": str(path),
            "sha256": sha256(path),
        }
        for layer, path in sources.items()
    },
    "title_changes": dict(changes),
    "original_manuscripts": len(data["manuscripts"]),
    "active_manuscripts": len(active),
    "inactive_manuscripts": len(inactive),
    "original_embedded_manuscripts": len(original_index),
    "active_embedded_manuscripts": len(corrected_index),
    "inactive_embedded_manuscripts": len(inactive_index),
    "active_embedding_statuses": dict(Counter(
        r.get("source_status", "unknown")
        for r in corrected_index
    )),
    "bibliography_entries": len(bibliography),
    "original_matrix_sha256": matrix_hash,
    "original_index_sha256": index_hash,
    "embedding_matrix_modified": False,
    "new_embeddings_generated": 0,
}

# All validation above precedes writes.

data["manuscripts"] = active

for layer, rows in data.items():
    write_jsonl(destinations[layer], rows)

write_jsonl(
    REG / "inactive-manuscripts-v1.jsonl",
    inactive
)

permanent = list(existing)

for entry in proposed:
    if entry not in permanent:
        permanent.append(entry)

write_jsonl(PERMANENT, permanent)
write_jsonl(EXCLUSIONS, exclusions)

# Generate a bibliography derivative without
# destroying the previous bibliography.

tsv = ["date\tprecision\ttitle"]

md = [
    "# Chronological Bibliography",
    "",
    "Dates represent the earliest available "
    "chronological evidence, not necessarily "
    "verified dates of composition.",
    "",
]

year = None

for r in bibliography:

    date = r.get("chronological_start") or "Undated"
    precision = r.get("chronological_precision") or ""
    title = r.get("display_title") or r["title"]

    title = normalize(title)

    tsv.append(f"{date}\t{precision}\t{title}")

    current_year = date[:4] if date != "Undated" else date

    if current_year != year:
        md.extend(["", f"## {current_year}", ""])
        year = current_year

    md.append(f"- {date}: {title}")

write_text(
    INVENTORY / "chronological-bibliography-corrected.tsv",
    "\n".join(tsv) + "\n"
)

write_text(
    INVENTORY / "chronological-bibliography-corrected.md",
    "\n".join(md) + "\n"
)

write_json(
    OUTPUT / "manuscript-index.json",
    corrected_index
)

write_json(
    OUTPUT / "inactive-manuscript-index.json",
    inactive_index
)

summary["corrected_index_sha256"] = sha256(
    OUTPUT / "manuscript-index.json"
)

summary["output_registries"] = {
    layer: {
        "path": str(path),
        "sha256": sha256(path),
    }
    for layer, path in destinations.items()
}

write_json(OUTPUT / "migration-manifest.json", summary)

assert sha256(matrix) == matrix_hash
assert sha256(index_path) == index_hash

print("\nMigration summary:")
print(json.dumps(summary, indent=2, ensure_ascii=False))

print("\nExcluded or alternative manuscripts:")

for r in inactive:
    print(
        r["analytical_exclusion_reason"],
        r["title"]
    )

print("\nOriginal embedding files verified unchanged.")
print("Corrected analytical index:", OUTPUT)
