#!/usr/bin/env python3

import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

META = RUN / "corrected-metadata-v1"
OUT = RUN / "corrected-geometry-v1"

OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    path.write_text(
        json.dumps(
            data, indent=2,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

def describe(x):
    x = np.asarray(x, dtype=np.float64)

    if not len(x):
        return None

    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "q01": float(np.quantile(x, .01)),
        "q05": float(np.quantile(x, .05)),
        "q25": float(np.quantile(x, .25)),
        "median": float(np.median(x)),
        "q75": float(np.quantile(x, .75)),
        "q95": float(np.quantile(x, .95)),
        "q99": float(np.quantile(x, .99)),
        "max": float(x.max()),
    }

manifest = read_json(
    META / "migration-manifest.json"
)

matrix_path = RUN / "manuscript-embeddings.npz"
index_path = META / "manuscript-index.json"

assert sha256(matrix_path) == (
    manifest["original_matrix_sha256"]
)

assert sha256(index_path) == (
    manifest["corrected_index_sha256"]
)

original = {
    r["manuscript_id"]: r
    for r in read_json(RUN / "manuscript-index.json")
}

all_records = read_json(index_path)

# Primary population: unflagged fulltext candidates.
records = [
    r for r in all_records
    if r["source_status"] == "fulltext_candidate"
]

assert records

for r in records:
    old = original[r["manuscript_id"]]

    for key in (
        "matrix_row",
        "chunk_start",
        "chunk_end",
        "text_sha256"
    ):
        assert r[key] == old[key], key

rows = np.array([
    r["matrix_row"] for r in records
], dtype=int)

assert len(np.unique(rows)) == len(rows)

with np.load(matrix_path, allow_pickle=False) as data:

    X = data["normalized_mean"][rows].astype(
        np.float64
    )

    M = data["componentwise_max"][rows].astype(
        np.float64
    )

    passages = data["chunks"]

assert np.isfinite(X).all()
assert np.isfinite(M).all()

assert np.allclose(
    np.linalg.norm(X, axis=1),
    1,
    atol=1e-5
)

n, d = X.shape

print("Primary manuscripts:", n)
print("Embedding dimensions:", d)

# --------------------------------------------------
# Global geometry
# --------------------------------------------------

G = np.clip(X @ X.T, -1, 1)

upper = G[np.triu_indices(n, k=1)]

global_mean = X.mean(axis=0)
global_resultant = np.linalg.norm(global_mean)

centered = X - global_mean

covariance = centered.T @ centered / (n - 1)

eigenvalues = np.linalg.eigvalsh(
    covariance
)[::-1]

eigenvalues = np.maximum(eigenvalues, 0)

p = eigenvalues / eigenvalues.sum()
positive = p[p > 0]

effective_rank = np.exp(
    -np.sum(positive * np.log(positive))
)

participation_ratio = 1 / np.sum(p ** 2)

cumulative = np.cumsum(p)

def dimensions_for(fraction):
    return int(
        np.searchsorted(cumulative, fraction) + 1
    )

spectrum = {
    "eigenvalues": eigenvalues.tolist(),
    "variance_fractions": p.tolist(),
    "cumulative_variance": cumulative.tolist(),
}

write_json(
    OUT / "covariance-spectrum.json",
    spectrum
)

# --------------------------------------------------
# Nearest neighbours
# --------------------------------------------------

neighbours = []

for i, r in enumerate(records):

    scores = G[i].copy()
    scores[i] = -np.inf

    # Exact duplicate texts are excluded from
    # nearest-neighbour selection, not from the
    # primary covariance population.

    for j, other in enumerate(records):
        if other["text_sha256"] == r["text_sha256"]:
            scores[j] = -np.inf

    order = np.argsort(scores)[::-1][:10]

    neighbours.append({
        "manuscript_id": r["manuscript_id"],
        "title": r.get("display_title", r["title"]),
        "date": r.get("date"),
        "neighbours": [
            {
                "manuscript_id":
                    records[j]["manuscript_id"],
                "title":
                    records[j].get(
                        "display_title",
                        records[j]["title"]
                    ),
                "cosine": float(scores[j])
            }
            for j in order
            if np.isfinite(scores[j])
        ]
    })

write_json(
    OUT / "manuscript-neighbours.json",
    neighbours
)

# --------------------------------------------------
# Internal manuscript geometry
# --------------------------------------------------

internal = []

for i, r in enumerate(records):

    start = r["chunk_start"]
    end = r["chunk_end"]

    assert 0 <= start < end <= len(passages)

    P = passages[start:end].astype(np.float64)

    assert np.isfinite(P).all()

    assert np.allclose(
        np.linalg.norm(P, axis=1),
        1,
        atol=1e-5
    )

    k = len(P)

    assert k == r["chunk_count"]

    mean = P.mean(axis=0)
    resultant = np.linalg.norm(mean)

    assert resultant > 0

    centroid = mean / resultant

    assert np.allclose(
        centroid, X[i], atol=1e-5
    )

    distances = 1 - np.clip(
        P @ centroid, -1, 1
    )

    dispersion = float(distances.mean())

    identity_error = abs(
        dispersion - (1 - resultant)
    )

    assert identity_error < 1e-5

    pairwise_mean = (
        float(
            (k * resultant ** 2 - 1) / (k - 1)
        )
        if k > 1 else None
    )

    internal.append({
        "manuscript_id": r["manuscript_id"],
        "title": r.get("display_title", r["title"]),
        "date": r.get("date"),
        "representation": r["representation"],
        "words": r["words"],
        "source_tokens": r["source_tokens"],
        "chunks": k,
        "resultant_length": float(resultant),
        "semantic_dispersion": dispersion,
        "mean_pairwise_passage_cosine": pairwise_mean,
        "median_centroid_distance":
            float(np.median(distances)),
        "maximum_centroid_distance":
            float(distances.max()),
        "dispersion_identity_error":
            float(identity_error)
    })

write_json(
    OUT / "internal-geometry.json",
    internal
)

# --------------------------------------------------
# Length-conditioned descriptive analysis
# --------------------------------------------------

multi = [
    r for r in internal if r["chunks"] > 1
]

dispersion = [
    r["semantic_dispersion"] for r in multi
]

log_length = np.log([
    r["source_tokens"] for r in multi
])

rho, pvalue = spearmanr(log_length, dispersion)

strata = {}

for low, high in (
    (2, 5),
    (6, 10),
    (11, 25),
    (26, 50),
    (51, 100),
    (101, 250),
    (251, float("inf"))
):

    subset = [
        r["semantic_dispersion"]
        for r in internal
        if low <= r["chunks"] <= high
    ]

    strata[f"{low}-{high}"] = describe(subset)

by_representation = {}

for representation in sorted({
    r["representation"] for r in internal
}):

    subset = [
        r["semantic_dispersion"]
        for r in multi
        if r["representation"] == representation
    ]

    by_representation[representation] = (
        describe(subset)
    )

max_norm = np.linalg.norm(
    M, axis=1, keepdims=True
)

assert np.all(max_norm > 0)

M = M / max_norm

pooling_agreement = np.sum(X * M, axis=1)

summary = {
    "analysis_version": "corrected-geometry-v1",
    "matrix_sha256": sha256(matrix_path),
    "corrected_index_sha256": sha256(index_path),
    "primary_manuscripts": n,
    "embedding_dimensions": d,
    "active_passages": sum(
        r["chunks"] for r in internal
    ),
    "global_resultant_length":
        float(global_resultant),
    "pairwise_manuscript_cosine":
        describe(upper),
    "effective_rank": float(effective_rank),
    "participation_ratio":
        float(participation_ratio),
    "dimensions_for_50_percent_variance":
        dimensions_for(.50),
    "dimensions_for_90_percent_variance":
        dimensions_for(.90),
    "dimensions_for_95_percent_variance":
        dimensions_for(.95),
    "variance_explained": {
        str(k): float(p[:k].sum())
        for k in (1, 5, 10, 20, 50, 100)
    },
    "mean_max_pooling_agreement":
        describe(pooling_agreement),
    "semantic_dispersion_all":
        describe([
            r["semantic_dispersion"]
            for r in internal
        ]),
    "semantic_dispersion_multiple_passages":
        describe(dispersion),
    "semantic_dispersion_by_chunk_count":
        strata,
    "semantic_dispersion_by_representation":
        by_representation,
    "log_length_dispersion_spearman": {
        "rho": float(rho),
        "unadjusted_pvalue": float(pvalue)
    },
    "new_embeddings_generated": 0
}

write_json(OUT / "summary.json", summary)

print(json.dumps(summary, indent=2))

eligible = [
    r for r in internal
    if r["chunks"] >= 20
]

print("\nHighest dispersion (at least 20 passages):")

for r in sorted(
    eligible,
    key=lambda r: r["semantic_dispersion"],
    reverse=True
)[:20]:

    print(
        f'{r["semantic_dispersion"]:.6f}',
        f'{r["chunks"]:5d}',
        r["title"]
    )

print("\nLowest dispersion (at least 20 passages):")

for r in sorted(
    eligible,
    key=lambda r: r["semantic_dispersion"]
)[:20]:

    print(
        f'{r["semantic_dispersion"]:.6f}',
        f'{r["chunks"]:5d}',
        r["title"]
    )

print("\nResults:", OUT)
