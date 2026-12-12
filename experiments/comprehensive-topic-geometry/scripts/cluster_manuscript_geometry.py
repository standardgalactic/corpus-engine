#!/usr/bin/env python3

import json
import hashlib
import time
from pathlib import Path
from itertools import combinations

import numpy as np

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
)
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

META = RUN / "corrected-metadata-v1"
OUT = RUN / "manuscript-clustering-v1"

OUT.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = (10, 20, 30, 50, 75, 100)
SEEDS = (42, 137, 271, 577, 997)
MAX_ITER = 300

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    tmp.replace(path)

def normalize(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    assert np.all(norms > 0)
    return X / norms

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

records = [
    r for r in read_json(index_path)
    if r["source_status"] == "fulltext_candidate"
]

rows = np.array([
    r["matrix_row"] for r in records
])

with np.load(matrix_path, allow_pickle=False) as data:
    X = data["normalized_mean"][rows].astype(
        np.float64
    )

assert len(X) == 1414
assert np.isfinite(X).all()
assert len(np.unique(rows)) == len(rows)

X = normalize(X)

mean = X.mean(axis=0)
centered = X - mean

with threadpool_limits(limits=4):

    pca = PCA(
        n_components=200,
        svd_solver="full"
    )

    projected = pca.fit_transform(X)

geometries = {
    "raw": X,
    "centered_normalized": normalize(centered),
    "centered_pca200_normalized": normalize(projected),
}

np.savez_compressed(
    OUT / "preprocessing.npz",
    global_mean=mean,
    pca_components=pca.components_,
    pca_mean=pca.mean_,
    pca_explained_variance=pca.explained_variance_,
    pca_explained_variance_ratio=pca.explained_variance_ratio_,
    matrix_rows=rows,
)

write_json(
    OUT / "manuscripts.json",
    [
        {
            "manuscript_id": r["manuscript_id"],
            "title": r.get("display_title", r["title"]),
            "date": r.get("date"),
            "matrix_row": r["matrix_row"],
        }
        for r in records
    ]
)

def spherical_kmeans(Y, k, seed):

    rng = np.random.default_rng(seed)
    n = len(Y)

    # Cosine-distance analogue of k-means++.

    chosen = [int(rng.integers(n))]
    closest = np.maximum(
        0, 1 - Y @ Y[chosen[0]]
    )

    while len(chosen) < k:

        weights = closest.copy()
        weights[chosen] = 0

        if weights.sum() > 0:
            j = int(rng.choice(
                n, p=weights / weights.sum()
            ))
        else:
            remaining = np.setdiff1d(
                np.arange(n), chosen
            )
            j = int(rng.choice(remaining))

        chosen.append(j)

        closest = np.minimum(
            closest,
            np.maximum(0, 1 - Y @ Y[j])
        )

    centers = Y[chosen].copy()
    previous = None
    converged = False

    for iteration in range(1, MAX_ITER + 1):

        scores = Y @ centers.T
        labels = scores.argmax(axis=1)

        counts = np.bincount(
            labels, minlength=k
        )

        if (
            previous is not None
            and np.array_equal(labels, previous)
            and np.all(counts > 0)
        ):
            converged = True
            break

        new_centers = np.zeros_like(centers)

        np.add.at(new_centers, labels, Y)

        norms = np.linalg.norm(
            new_centers, axis=1
        )

        empty = np.flatnonzero(norms < 1e-12)

        if len(empty):

            # Reinitialize empty clusters using
            # poorly represented observations.

            assigned = scores[
                np.arange(n), labels
            ]

            worst = np.argsort(assigned)

            for c, j in zip(empty, worst):
                new_centers[c] = Y[j]

        centers = normalize(new_centers)
        previous = labels.copy()

    scores = Y @ centers.T
    labels = scores.argmax(axis=1)

    loss = float(np.sum(
        1 - np.clip(
            scores[np.arange(n), labels], -1, 1
        )
    ))

    return labels, centers, loss, iteration, converged

def evaluate(Y, labels, k):

    counts = np.bincount(labels, minlength=k)
    occupied = counts[counts > 0]

    probabilities = occupied / len(labels)

    entropy = float(
        -np.sum(
            probabilities * np.log(probabilities)
        )
    )

    unique = len(occupied)

    return {
        "occupied_clusters": unique,
        "minimum_cluster_size": int(counts.min()),
        "maximum_cluster_size": int(counts.max()),
        "singleton_clusters": int(np.sum(counts == 1)),
        "cluster_size_entropy": entropy,
        "normalized_cluster_size_entropy":
            entropy / np.log(k),
        "effective_cluster_count": float(np.exp(entropy)),
        "cosine_silhouette": (
            float(silhouette_score(
                Y, labels, metric="cosine"
            ))
            if 1 < unique < len(labels)
            else None
        ),
        "raw_geometry_cosine_silhouette": (
            float(silhouette_score(
                X, labels, metric="cosine"
            ))
            if 1 < unique < len(labels)
            else None
        ),
    }

summary = {
    "version": "manuscript-clustering-v1",
    "matrix_sha256": manifest["original_matrix_sha256"],
    "index_sha256": manifest["corrected_index_sha256"],
    "manuscripts": len(records),
    "resolutions": list(RESOLUTIONS),
    "seeds": list(SEEDS),
    "pca_variance_retained": float(
        pca.explained_variance_ratio_.sum()
    ),
    "conditions": [],
}

representatives = {}

started = time.monotonic()

with threadpool_limits(limits=4):

    for geometry, Y in geometries.items():

        for algorithm in ("euclidean", "spherical"):

            for k in RESOLUTIONS:

                condition = (
                    f"{geometry}/{algorithm}/k{k}"
                )

                directory = OUT / condition
                directory.mkdir(
                    parents=True, exist_ok=True
                )

                partitions = []
                metrics = []

                for seed in SEEDS:

                    if algorithm == "euclidean":

                        model = KMeans(
                            n_clusters=k,
                            random_state=seed,
                            n_init=1,
                            max_iter=MAX_ITER,
                            tol=1e-6,
                            algorithm="lloyd",
                        ).fit(Y)

                        labels = model.labels_
                        centers = model.cluster_centers_
                        loss = float(model.inertia_)
                        iterations = int(model.n_iter_)
                        converged = iterations < MAX_ITER

                    else:

                        (
                            labels,
                            centers,
                            loss,
                            iterations,
                            converged
                        ) = spherical_kmeans(Y, k, seed)

                    result = {
                        "seed": seed,
                        "objective": loss,
                        "iterations": iterations,
                        "converged": bool(converged),
                        **evaluate(Y, labels, k),
                    }

                    partitions.append(labels.copy())
                    metrics.append(result)

                    np.savez_compressed(
                        directory / f"seed-{seed}.npz",
                        labels=labels,
                        centers=centers
                    )

                # Stability across the five seeds.

                stability = np.eye(len(SEEDS))

                for a, b in combinations(
                    range(len(SEEDS)), 2
                ):
                    ari = adjusted_rand_score(
                        partitions[a], partitions[b]
                    )

                    stability[a, b] = ari
                    stability[b, a] = ari

                pairwise = stability[
                    np.triu_indices(len(SEEDS), k=1)
                ]

                # Choose the partition with highest
                # average agreement with other seeds.

                representative = int(
                    np.argmax(stability.mean(axis=1))
                )

                representative_labels = (
                    partitions[representative]
                )

                representatives[condition] = (
                    representative_labels
                )

                silhouettes = [
                    m["cosine_silhouette"]
                    for m in metrics
                    if m["cosine_silhouette"] is not None
                ]

                entry = {
                    "condition": condition,
                    "geometry": geometry,
                    "algorithm": algorithm,
                    "k": k,
                    "mean_pairwise_ari":
                        float(pairwise.mean()),
                    "minimum_pairwise_ari":
                        float(pairwise.min()),
                    "mean_cosine_silhouette": (
                        float(np.mean(silhouettes))
                        if silhouettes else None
                    ),
                    "representative_seed":
                        SEEDS[representative],
                    "representative_metrics":
                        metrics[representative],
                    "seed_metrics": metrics,
                    "stability_matrix":
                        stability.tolist(),
                }

                write_json(
                    directory / "summary.json",
                    entry
                )

                summary["conditions"].append(entry)

                print(
                    f"{condition:45s}",
                    f"ARI={entry['mean_pairwise_ari']:.4f}",
                    f"sil={entry['mean_cosine_silhouette']:.4f}",
                    f"seed={SEEDS[representative]}",
                    flush=True
                )

# Compare representative partitions at the same
# resolution across preprocessing and algorithms.

comparisons = []

for k in RESOLUTIONS:

    conditions = [
        name for name in representatives
        if name.endswith(f"/k{k}")
    ]

    for a, b in combinations(conditions, 2):

        comparisons.append({
            "k": k,
            "condition_a": a,
            "condition_b": b,
            "adjusted_rand_index": float(
                adjusted_rand_score(
                    representatives[a],
                    representatives[b]
                )
            ),
        })

write_json(
    OUT / "cross-condition-agreement.json",
    comparisons
)

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(OUT / "summary.json", summary)

print("\nCompleted conditions:", len(summary["conditions"]))
print("Fitted partitions:", len(summary["conditions"]) * len(SEEDS))
print("Elapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
