import json
from pathlib import Path
from collections import Counter

home = Path.home()
out = Path("experiments/topic-coverage")

docs = {
    r["id"]: r
    for r in map(json.loads, Path(
        "experiments/representational-sufficiency/"
        "inventory-v4/documents.jsonl"
    ).open())
}

artifacts = {
    r["artifact_id"]: r
    for r in map(json.loads, (
        home / "corpus-inventory/chronology/derived/"
        "unified-chronology-v5.jsonl"
    ).open())
}

coverage = list(map(json.loads, (
    out / "coverage.jsonl"
).open()))

counts = Counter()
results = []

def words(record, field):
    return len((record.get(field) or "").split())

for group in coverage:

    if group["status"] != "not_located":
        continue

    sources = [
        artifacts[aid]
        for aid in group["artifact_ids"]
        if artifacts[aid]["artifact_type"] == "latex_document"
    ]

    available = [
        docs[r["document_id"]]
        for r in sources
        if r["document_id"] in docs
    ]

    missing = [
        r["document_id"]
        for r in sources
        if r["document_id"] not in docs
    ]

    maxima = {
        field: max(
            (words(d, field) for d in available),
            default=0
        )
        for field in (
            "abstract",
            "introduction",
            "conclusion",
            "body",
            "document_text",
        )
    }

    if not sources:
        status = "pdf_only"

    elif not available:
        status = "source_not_in_extracted_inventory"

    elif maxima["abstract"] >= 50:
        status = "usable_abstract"

    elif maxima["introduction"] >= 100:
        status = "usable_introduction"

    elif maxima["body"] >= 100:
        status = "usable_body"

    elif maxima["document_text"] >= 100:
        status = "usable_document_text"

    else:
        status = "requires_new_extraction"

    counts[status] += 1

    results.append({
        "title": group["title"],
        "date": group["date"],
        "status": status,
        "artifact_ids": group["artifact_ids"],
        "available_document_ids": [
            d["id"] for d in available
        ],
        "missing_document_ids": missing,
        "maximum_word_counts": maxima,
    })

assert len(results) == 568

with (out / "recoverability.jsonl").open("w") as f:
    for r in results:
        f.write(json.dumps(
            r, ensure_ascii=False
        ) + "\n")

summary = {
    "extracted_document_records": len(docs),
    "omitted_groups_examined": len(results),
    "recoverability": dict(counts),
    "groups_with_missing_source_ids": sum(
        bool(r["missing_document_ids"])
        for r in results
    ),
}

(out / "recoverability-summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))
