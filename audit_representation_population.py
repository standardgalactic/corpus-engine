import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median, mean

from corpus_configuration import inventory_directory

ROOT = inventory_directory()
REP = ROOT / "representations"
OUTPUT = ROOT / "representation-audit"
OUTPUT.mkdir(exist_ok=True)

SOURCES = {
    "extractive": (
        REP / "extractive-v1/full/representations.jsonl"
    ),
    "abstract_compression": (
        REP / "abstract-compression-v1/full/representations.jsonl"
    ),
    "hierarchical": (
        REP / "hierarchical-population-v1/"
        "192e0f320c52ae69/full/representations.jsonl"
    ),
}

EXPECTED = {
    "A": 1,
    "B": 1,
    "C": 1,
    "D": 1,
    "E": 1,
    "F": 1,
    "G": 1,
    "H": 1,
    "I": 1,
    "I2": 1,
    "J1": 5,
    "J2": 5,
    "K": 1,
}

ACCEPTED = {"ok", "ok_exact", "ok_approximate"}
ORDER = list(EXPECTED)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(name, data):
    path = OUTPUT / name
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    temporary.replace(path)


def distribution(values):
    if not values:
        return None
    return {
        "minimum": min(values),
        "median": median(values),
        "mean": mean(values),
        "maximum": max(values),
    }


def accepted(record):
    return (
        record.get("status") in ACCEPTED
        and isinstance(record.get("text"), str)
        and bool(record["text"].strip())
        and isinstance(record.get("token_count"), int)
        and record["token_count"] > 0
    )


population_path = ROOT / "selected-manuscripts.json"
selected = json.loads(population_path.read_text())

population = {
    r["document_id"]: r for r in selected
}

if len(population) != len(selected):
    raise RuntimeError("Duplicate selected document identifiers")

records = defaultdict(list)
status_counts = defaultdict(Counter)
source_manifest = {}
anomalies = []
total = 0

for family, path in SOURCES.items():
    count = 0

    for record in read_jsonl(path):
        doc = record["document_id"]
        condition = record["condition"]

        if doc not in population:
            anomalies.append({
                "type": "unexpected_document",
                "document_id": doc,
                "source": family,
            })
            continue

        if condition not in EXPECTED:
            anomalies.append({
                "type": "unexpected_condition",
                "document_id": doc,
                "condition": condition,
            })
            continue

        records[doc, condition].append(record)
        status_counts[condition][record["status"]] += 1
        count += 1
        total += 1

    source_manifest[family] = {
        "path": str(path.relative_to(ROOT)),
        "sha256": digest(path),
        "records": count,
    }

available_any = defaultdict(set)
available_all = defaultdict(set)
condition_summary = {}
document_availability = []

for doc in population:
    row = {"document_id": doc, "conditions": {}}

    for condition, expected in EXPECTED.items():
        group = records[doc, condition]
        good = [r for r in group if accepted(r)]

        if len(group) != expected:
            anomalies.append({
                "type": "record_count_mismatch",
                "document_id": doc,
                "condition": condition,
                "expected": expected,
                "actual": len(group),
            })

        if good:
            available_any[condition].add(doc)

        if len(group) == expected and len(good) == expected:
            available_all[condition].add(doc)

        row["conditions"][condition] = {
            "records": len(group),
            "accepted": len(good),
            "statuses": dict(
                Counter(r["status"] for r in group)
            ),
        }

    document_availability.append(row)

for condition, expected in EXPECTED.items():
    group = [
        r
        for doc in population
        for r in records[doc, condition]
    ]

    good = [r for r in group if accepted(r)]
    tokens = [r["token_count"] for r in good]

    condition_summary[condition] = {
        "expected_records": len(population) * expected,
        "actual_records": len(group),
        "accepted_records": len(good),
        "documents_any_accepted": len(
            available_any[condition]
        ),
        "documents_all_accepted": len(
            available_all[condition]
        ),
        "statuses": dict(status_counts[condition]),
        "accepted_token_distribution": distribution(tokens),
    }

# Independently check recorded length-matching relationships.

MATCHES = {
    "D": "C",
    "E": "B",
    "F": "B",
    "I2": "I",
    "J1": "B",
    "J2": "I",
    "K": "B",
}

match_summary = {}

for condition, parent in MATCHES.items():
    errors = []
    relative_errors = []
    exact = 0
    within_five_percent = 0
    checked = 0

    for doc in population:
        parents = records[doc, parent]

        if len(parents) != 1 or not accepted(parents[0]):
            continue

        target = parents[0]["token_count"]

        for record in records[doc, condition]:
            actual = record.get("token_count")

            if not isinstance(actual, int) or actual <= 0:
                continue

            if not record.get("text"):
                continue

            error = abs(actual - target)
            relative = error / target

            checked += 1
            errors.append(error)
            relative_errors.append(relative)
            exact += error == 0
            within_five_percent += relative <= 0.05

            tolerance = (
                0.05 if condition in {"I2", "K"} else 0
            )

            if accepted(record) and relative > tolerance:
                anomalies.append({
                    "type": "accepted_length_mismatch",
                    "document_id": doc,
                    "condition": condition,
                    "actual_tokens": actual,
                    "target_tokens": target,
                    "relative_error": relative,
                })

    match_summary[condition] = {
        "parent_condition": parent,
        "nonempty_outputs_checked": checked,
        "exact_matches": exact,
        "within_five_percent": within_five_percent,
        "absolute_token_error": distribution(errors),
        "relative_token_error": distribution(relative_errors),
    }

# Paired availability, requiring all five replicates for
# random-excerpt conditions in the stricter analysis.

pairwise = {}

for a, b in combinations(ORDER, 2):
    pairwise[f"{a}-{b}"] = {
        "any_accepted": len(
            available_any[a] & available_any[b]
        ),
        "all_replicates_accepted": len(
            available_all[a] & available_all[b]
        ),
    }

contrasts = [
    ("C", "D"),
    ("E", "J1"),
    ("F", "J1"),
    ("I", "I2"),
    ("I", "J2"),
    ("J1", "J2"),
    ("B", "C"),
    ("B", "K"),
    ("G", "H"),
]

contrast_summary = {}

for a, b in contrasts:
    strict = available_all[a] & available_all[b]
    permissive = available_any[a] & available_any[b]

    contrast_summary[f"{a}-{b}"] = {
        "strict_documents": len(strict),
        "any_replicate_documents": len(permissive),
        "strict_document_ids": sorted(strict),
    }

complete_cases = set(population)

for condition in ORDER:
    complete_cases &= available_all[condition]

summary = {
    "inventory": ROOT.name,
    "population_size": len(population),
    "population_file_sha256": digest(population_path),
    "expected_records": (
        len(population) * sum(EXPECTED.values())
    ),
    "recognized_records": total,
    "sources": source_manifest,
    "conditions": condition_summary,
    "length_matching": match_summary,
    "complete_case_documents": len(complete_cases),
    "anomaly_count": len(anomalies),
    "confirmatory_population_frozen": False,
}

write_json("audit-summary.json", summary)
write_json("document-availability.json", document_availability)
write_json("pairwise-availability.json", pairwise)
write_json("contrast-availability.json", contrast_summary)
write_json("integrity-anomalies.json", anomalies)

print("\nREPRESENTATION POPULATION AUDIT")
print("=" * 72)
print(f"Selected manuscripts: {len(population)}")
print(f"Representation records: {total}")
print(f"Integrity anomalies: {len(anomalies)}")

print("\nCONDITION AVAILABILITY")
print(f"{'Condition':<10}{'Accepted':>12}{'Expected':>12}"
      f"{'Any docs':>12}{'All docs':>12}")

for condition, result in condition_summary.items():
    print(
        f"{condition:<10}"
        f"{result['accepted_records']:>12}"
        f"{result['expected_records']:>12}"
        f"{result['documents_any_accepted']:>12}"
        f"{result['documents_all_accepted']:>12}"
    )

print("\nLENGTH MATCHING")

for condition, result in match_summary.items():
    print(
        f"{condition:<4} "
        f"exact={result['exact_matches']:>4} "
        f"within 5%={result['within_five_percent']:>4} "
        f"checked={result['nonempty_outputs_checked']:>4}"
    )

print("\nPAIRED CONTRAST AVAILABILITY")

for contrast, result in contrast_summary.items():
    print(
        f"{contrast:<10}"
        f"strict={result['strict_documents']:>4}  "
        f"any={result['any_replicate_documents']:>4}"
    )

print(f"\nComplete cases across all conditions: "
      f"{len(complete_cases)}")
print(f"Output: {OUTPUT}")
