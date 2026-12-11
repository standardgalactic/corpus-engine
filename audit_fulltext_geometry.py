"""Audit full-text embedding geometry and pooling sensitivity."""

import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from corpus_configuration import inventory_directory

ROOT = inventory_directory()

RUN = (
    ROOT / "representations"
    / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0"
)

FULL = RUN / "full"
OUTPUT = RUN / "geometry-audit"
OUTPUT.mkdir(exist_ok=True)

METHODS = (
    "normalized_mean",
    "componentwise_max",
    "section_balanced_mean",
)

index = json.loads(
    (FULL / "document-index.json").read_text()
)

population = json.loads(
    (ROOT / "selected-manuscripts.json").read_text()
)

population = {
    r["document_id"]: r for r in population
}

assert len(index) == len(population) == 456
assert len({r["document_id"] for r in index}) == 456
assert {r["document_id"] for r in index} == set(population)


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "minimum": float(np.min(values)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(np.max(values)),
        "standard_deviation": float(np.std(values)),
    }


def cosine(a, b):
    return float(np.clip(np.dot(a, b), -1, 1))


def validate(matrix):
    assert np.isfinite(matrix).all()
    assert np.allclose(
        np.linalg.norm(matrix, axis=-1),
        1.0,
        atol=1e-5,
    )


with np.load(
    FULL / "document-embeddings.npz",
    allow_pickle=False,
) as data:
    matrices = {
        method: data[method].copy()
        for method in METHODS
    }

for method, matrix in matrices.items():
    assert matrix.shape == (456, 768)
    validate(matrix)

records = []

for i, record in enumerate(index):
    doc = record["document_id"]

    path = RUN / "completed" / record["vectors_file"]

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == record["vectors_sha256"]

    with np.load(path, allow_pickle=False) as data:
        chunks = data["chunks"].copy()

        assert chunks.shape == (
            record["chunk_count"], 768
        )

        validate(chunks)

        for method in METHODS:
            assert np.allclose(
                data[method],
                matrices[method][i],
                atol=1e-6,
            )

    centroid = chunks.mean(axis=0)
    concentration = float(np.linalg.norm(centroid))

    n = len(chunks)

    # Mean pairwise cosine without constructing
    # the full chunk-by-chunk similarity matrix.
    if n > 1:
        vectors64 = chunks.astype(np.float64)
        summed = vectors64.sum(axis=0)

        pairwise_cosine = float(np.clip(
            (
                np.dot(summed, summed)
                - np.sum(vectors64 * vectors64)
            ) / (n * (n - 1)),
            -1,
            1,
        ))
    else:
        pairwise_cosine = None

    section_counts = {}

    for chunk in record["chunks"]:
        section = chunk["section"]
        section_counts[section] = (
            section_counts.get(section, 0) + 1
        )

    section_proportions = np.array([
        section_counts.get(section, 0) / n
        for section in (
            "introduction", "body", "conclusion"
        )
    ])

    section_imbalance = float(
        np.sum(np.abs(section_proportions - 1 / 3))
        / (4 / 3)
    )

    mean_vector = matrices["normalized_mean"][i]
    max_vector = matrices["componentwise_max"][i]
    balanced = matrices["section_balanced_mean"][i]

    records.append({
        "document_id": doc,
        "title": record["title"],
        "substantive_words": population[doc][
            "substantive_words"
        ],
        "chunk_count": n,
        "section_chunk_counts": section_counts,
        "section_imbalance": section_imbalance,
        "centroid_concentration": concentration,
        "mean_pairwise_chunk_cosine": pairwise_cosine,
        "semantic_dispersion": (
            1 - pairwise_cosine
            if pairwise_cosine is not None else None
        ),
        "mean_max_cosine": cosine(
            mean_vector, max_vector
        ),
        "mean_balanced_cosine": cosine(
            mean_vector, balanced
        ),
        "max_balanced_cosine": cosine(
            max_vector, balanced
        ),
    })

FIELDS = (
    "substantive_words",
    "chunk_count",
    "section_imbalance",
    "centroid_concentration",
    "mean_pairwise_chunk_cosine",
    "semantic_dispersion",
    "mean_max_cosine",
    "mean_balanced_cosine",
    "max_balanced_cosine",
)

distributions = {
    field: describe([
        r[field] for r in records
        if r[field] is not None
    ])
    for field in FIELDS
}

correlations = {}

for predictor in (
    "substantive_words",
    "chunk_count",
    "section_imbalance",
    "semantic_dispersion",
):
    for outcome in (
        "mean_max_cosine",
        "mean_balanced_cosine",
        "max_balanced_cosine",
    ):
        valid = [
            r for r in records
            if r[predictor] is not None
        ]

        result = spearmanr(
            [r[predictor] for r in valid],
            [r[outcome] for r in valid],
        )

        correlations[f"{predictor}:{outcome}"] = {
            "n": len(valid),
            "spearman_rho": (
                float(result.statistic)
                if np.isfinite(result.statistic)
                else None
            ),
        }

# Compare neighbourhoods under different pooling methods.

neighbours = {}

for method, matrix in matrices.items():
    similarity = matrix @ matrix.T
    np.fill_diagonal(similarity, -np.inf)

    neighbours[method] = np.argsort(
        -similarity, axis=1, kind="stable"
    )

neighbourhood_overlap = {}

for i, a in enumerate(METHODS):
    for b in METHODS[i+1:]:
        for k in (5, 10, 20, 50):
            overlaps = [
                len(
                    set(neighbours[a][j, :k])
                    & set(neighbours[b][j, :k])
                ) / k
                for j in range(len(index))
            ]

            neighbourhood_overlap[
                f"{a}:{b}:k={k}"
            ] = describe(overlaps)

summary = {
    "population_size": len(records),
    "total_chunks": sum(
        r["chunk_count"] for r in records
    ),
    "embedding_dimension": 768,
    "numerical_validation": "passed",
    "distributions": distributions,
    "exploratory_correlations": correlations,
    "neighbourhood_overlap": neighbourhood_overlap,
    "confirmatory_population_frozen": False,
}

for name, value in (
    ("document-geometry.json", records),
    ("geometry-summary.json", summary),
):
    path = OUTPUT / name
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value, indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(path)

print("\nFULL-TEXT GEOMETRY AUDIT")
print("=" * 72)
print("Documents:", len(records))
print("Chunks:", summary["total_chunks"])
print("Numerical validation: passed")

print("\nDISTRIBUTIONS")

for field, stats in distributions.items():
    print(
        f"{field:<30} "
        f"mean={stats['mean']:.4f} "
        f"median={stats['median']:.4f} "
        f"min={stats['minimum']:.4f} "
        f"max={stats['maximum']:.4f}"
    )

print("\nEXPLORATORY SPEARMAN CORRELATIONS")

for name, result in correlations.items():
    rho = result["spearman_rho"]
    value = f"{rho:+.4f}" if rho is not None else "undefined"
    print(f"{name:<48} {value}")

print("\nNEIGHBOURHOOD OVERLAP")

for name, stats in neighbourhood_overlap.items():
    print(f"{name:<60} {stats['mean']:.4f}")

print("\nOutput:", OUTPUT)
