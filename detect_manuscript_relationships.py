#!/usr/bin/env python3

import csv
import json
import re

from collections import Counter
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = (
    Path(__file__).resolve().parent
    / "experiments"
    / "representational-sufficiency"
    / "inventory-v2"
)


def normalize(text):
    return re.sub(
        r"\s+",
        " ",
        text.casefold(),
    ).strip()


def similarity_matrix(texts, **options):
    vectorizer = TfidfVectorizer(
        dtype=np.float32,
        **options,
    )

    matrix = vectorizer.fit_transform(texts)

    return cosine_similarity(matrix)


with (ROOT / "eligible-documents.jsonl").open(
    encoding="utf-8"
) as stream:
    documents = [
        json.loads(line)
        for line in stream
    ]


print(f"Eligible documents: {len(documents):,}")

titles = [
    normalize(record["title"])
    for record in documents
]

abstracts = [
    normalize(record["abstract"])
    for record in documents
]

bodies = [
    normalize(
        record["introduction"]
        + "\n"
        + record["body"]
        + "\n"
        + record["conclusion"]
    )
    for record in documents
]


print("Computing title similarities...")

title_similarity = similarity_matrix(
    titles,
    analyzer="char_wb",
    ngram_range=(3, 5),
    sublinear_tf=True,
)


print("Computing abstract similarities...")

abstract_similarity = similarity_matrix(
    abstracts,
    analyzer="word",
    ngram_range=(1, 2),
    sublinear_tf=True,
)


print("Computing body similarities...")

body_similarity = similarity_matrix(
    bodies,
    analyzer="word",
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
)


candidates = {}
within_family = []


for i in range(len(documents)):
    for j in range(i + 1, len(documents)):

        a = documents[i]
        b = documents[j]

        t = float(title_similarity[i, j])
        s = float(abstract_similarity[i, j])
        f = float(body_similarity[i, j])

        family_a = a["provisional_family_id"]
        family_b = b["provisional_family_id"]

        pair = {
            "family_a": family_a,
            "family_b": family_b,
            "document_a": a["id"],
            "document_b": b["id"],
            "title_a": a["title"],
            "title_b": b["title"],
            "author_a": a["author"],
            "author_b": b["author"],
            "date_a": a["date"],
            "date_b": b["date"],
            "paths_a": a["paths"],
            "paths_b": b["paths"],
            "title_similarity": round(t, 6),
            "abstract_similarity": round(s, 6),
            "body_similarity": round(f, 6),
        }

        if family_a == family_b:

            within_family.append(pair)
            continue

        reasons = []

        if f >= 0.85:
            reasons.append("very_high_body_similarity")

        if s >= 0.90 and f >= 0.50:
            reasons.append("abstract_and_body_continuity")

        if t >= 0.80 and f >= 0.45:
            reasons.append("title_and_body_continuity")

        if s >= 0.75 and f >= 0.70:
            reasons.append("combined_textual_continuity")

        if not reasons:
            continue

        score = (
            0.15 * t
            + 0.30 * s
            + 0.55 * f
        )

        pair["review_score"] = round(score, 6)
        pair["candidate_reasons"] = reasons
        pair["review_status"] = "unreviewed"

        key = tuple(sorted([
            family_a,
            family_b,
        ]))

        if key not in candidates:
            candidates[key] = pair

        elif (
            score
            > candidates[key]["review_score"]
        ):
            candidates[key] = pair


relationships = sorted(
    candidates.values(),
    key=lambda pair: -pair["review_score"],
)

within_family.sort(
    key=lambda pair: pair["body_similarity"]
)


def write_json(filename, data):
    (ROOT / filename).write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )


def write_tsv(filename, records, fields):
    with (ROOT / filename).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )

        writer.writeheader()

        for record in records:
            writer.writerow(record)


write_json(
    "candidate-family-relationships.json",
    relationships,
)

write_json(
    "within-family-similarities.json",
    within_family,
)


write_tsv(
    "candidate-family-relationships.tsv",
    relationships,
    [
        "review_score",
        "title_similarity",
        "abstract_similarity",
        "body_similarity",
        "title_a",
        "title_b",
        "family_a",
        "family_b",
        "document_a",
        "document_b",
        "review_status",
    ],
)

write_tsv(
    "within-family-similarities.tsv",
    within_family,
    [
        "body_similarity",
        "abstract_similarity",
        "title_similarity",
        "title_a",
        "title_b",
        "family_a",
        "document_a",
        "document_b",
    ],
)


reason_counts = Counter(
    reason
    for pair in relationships
    for reason in pair["candidate_reasons"]
)

summary = {
    "eligible_documents": len(documents),
    "provisional_families": len({
        record["provisional_family_id"]
        for record in documents
    }),
    "document_pairs_examined": (
        len(documents)
        * (len(documents) - 1)
        // 2
    ),
    "within_family_pairs": len(within_family),
    "candidate_cross_family_relationships":
        len(relationships),
    "candidate_reason_counts": dict(reason_counts),
    "automatic_family_merges": 0,
    "family_identification_verified": False,
    "confirmatory_sample_selected": False,
}

write_json(
    "family-relationship-audit.json",
    summary,
)

print()
print(json.dumps(summary, indent=2))

print("\nStrongest cross-family candidates:\n")

for pair in relationships[:30]:
    print(
        f'Score: {pair["review_score"]:.3f}  '
        f'Title: {pair["title_similarity"]:.3f}  '
        f'Abstract: {pair["abstract_similarity"]:.3f}  '
        f'Body: {pair["body_similarity"]:.3f}'
    )

    print(f'  A: {pair["title_a"]}')
    print(f'  B: {pair["title_b"]}')
    print()

print("\nLeast similar within-family pairs:\n")

for pair in within_family[:15]:
    print(
        f'Body: {pair["body_similarity"]:.3f}  '
        f'Abstract: {pair["abstract_similarity"]:.3f}'
    )

    print(f'  A: {pair["title_a"]}')
    print(f'  B: {pair["title_b"]}')
    print()
