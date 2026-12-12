#!/usr/bin/env python3

import json
import hashlib
import time
from pathlib import Path
from itertools import combinations

import numpy as np

from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

META = RUN / "corrected-metadata-v1"
OUT = RUN / "passage-clustering-v1"

OUT.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = (25, 50, 100, 200, 400)
SEEDS = (42, 137, 271, 577, 997)

DIM = 200
MAX_ITER = 150
BATCH = 4096
THREADS = 4

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            data, indent=2,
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

indices = []
owners = []

for i, r in enumerate(records):

    start = r["chunk_start"]
    end = r["chunk_end"]

    assert end - start == r["chunk_count"]

    indices.extend(range(start, end))
    owners.extend([i] * (end - start))

indices = np.asarray(indices, dtype=np.int64)
owners = np.asarray(owners, dtype=np.int32)

assert len(np.unique(indices)) == len(indices)

with np.load(matrix_path, allow_pickle=False) as data:
    X = data["chunks"][indices].astype(np.float32)

assert len(X) == 53700
assert len(records) == 1414
assert np.isfinite(X).all()

X = normalize(X)

counts = np.bincount(
    owners, minlength=len(records)
)

weights = {
    "passage_balanced": np.ones(
        len(X), dtype=np.float64
    ),
    "manuscript_balanced": (
        1.0 / counts[owners]
    ),
}

assert np.allclose(
    np.bincount(
        owners,
        weights=weights["manuscript_balanced"]
    ),
    1
)

started = time.monotonic()

print("Fitting passage PCA...", flush=True)

with threadpool_limits(limits=THREADS):

    pca = PCA(
        n_components=DIM,
        svd_solver="randomized",
        random_state=42,
        iterated_power=7,
    )

    Y = normalize(
        pca.fit_transform(X).astype(np.float32)
    )

variance_retained = float(
    pca.explained_variance_ratio_.sum()
)

print(
    "Passage PCA variance retained:",
    variance_retained,
    flush=True
)

np.savez_compressed(
    OUT / "preprocessing.npz",
    pca_components=pca.components_,
    pca_mean=pca.mean_,
    pca_explained_variance_ratio=(
        pca.explained_variance_ratio_
    ),
    original_passage_indices=indices,
    manuscript_owners=owners,
)

write_json(
    OUT / "manuscripts.json",
    [
        {
            "manuscript_id": r["manuscript_id"],
            "title": r.get("display_title", r["title"]),
            "date": r.get("date"),
            "chunk_count": r["chunk_count"],
        }
        for r in records
    ]
)

def assign(Y, centers):

    labels = np.empty(len(Y), dtype=np.int32)
    scores = np.empty(len(Y), dtype=np.float32)

    for start in range(0, len(Y), BATCH):

        end = min(start + BATCH, len(Y))

        S = Y[start:end] @ centers.T

        local = S.argmax(axis=1)

        labels[start:end] = local

        scores[start:end] = S[
            np.arange(end - start), local
        ]

    return labels, scores

def initialize(Y, w, k, rng):

    chosen = [
        int(rng.choice(len(Y), p=w / w.sum()))
    ]

    closest = np.maximum(
        0, 1 - Y @ Y[chosen[0]]
    )

    while len(chosen) < k:

        probability = w * closest
        probability[chosen] = 0

        if probability.sum() > 0:

            j = int(rng.choice(
                len(Y),
                p=probability / probability.sum()
            ))

        else:

            remaining = np.setdiff1d(
                np.arange(len(Y)), chosen
            )

            j = int(rng.choice(remaining))

        chosen.append(j)

        closest = np.minimum(
            closest,
            np.maximum(0, 1 - Y @ Y[j])
        )

    return Y[chosen].copy()

def spherical(Y, w, k, seed):

    rng = np.random.default_rng(seed)

    centers = initialize(Y, w, k, rng)

    weighted_Y = (
        Y * w[:, None]
    ).astype(np.float32)

    previous = None
    converged = False

    for iteration in range(1, MAX_ITER + 1):

        labels, scores = assign(Y, centers)

        occupied = np.bincount(
            labels, minlength=k
        )

        if (
            previous is not None
            and np.array_equal(labels, previous)
            and np.all(occupied > 0)
        ):
            converged = True
            break

        new_centers = np.zeros_like(centers)

        np.add.at(
            new_centers,
            labels,
            weighted_Y
        )

        norms = np.linalg.norm(
            new_centers, axis=1
        )

        empty = np.flatnonzero(norms < 1e-12)

        if len(empty):

            worst = np.argsort(
                w * (1 - np.clip(scores, -1, 1))
            )[::-1]

            for c, j in zip(empty, worst):
                new_centers[c] = Y[j]

        centers = normalize(new_centers)
        previous = labels.copy()

    labels, scores = assign(Y, centers)

    loss = float(
        np.sum(w * (1 - np.clip(scores, -1, 1)))
        / w.sum()
    )

    return labels, centers, loss, iteration, converged

def topic_statistics(labels, k):

    table = np.zeros(
        (len(records), k),
        dtype=np.int32
    )

    np.add.at(table, (owners, labels), 1)

    distributions = (
        table / counts[:, None]
    )

    assert np.allclose(
        distributions.sum(axis=1), 1
    )

    safe = np.maximum(distributions, 1e-30)

    entropy = -np.sum(
        distributions * np.log(safe),
        axis=1
    )

    return table, distributions, entropy

summary = {
    "version": "passage-clustering-v1",
    "matrix_sha256": manifest["original_matrix_sha256"],
    "index_sha256": manifest["corrected_index_sha256"],
    "manuscripts": len(records),
    "passages": len(Y),
    "dimensions": DIM,
    "pca_variance_retained": variance_retained,
    "resolutions": list(RESOLUTIONS),
    "seeds": list(SEEDS),
    "max_iter": MAX_ITER,
    "conditions": [],
}

representatives = {}

with threadpool_limits(limits=THREADS):

    for name, w in weights.items():

        for k in RESOLUTIONS:

            directory = OUT / name / f"k{k}"
            directory.mkdir(
                parents=True, exist_ok=True
            )

            partitions = []
            metrics = []

            for seed in SEEDS:

                start_time = time.monotonic()

                labels, centers, loss, it, converged = (
                    spherical(Y, w, k, seed)
                )

                partitions.append(labels.copy())

                occupied = np.bincount(
                    labels, minlength=k
                )

                result = {
                    "seed": seed,
                    "weighted_mean_cosine_loss": loss,
                    "iterations": it,
                    "converged": converged,
                    "occupied_clusters": int(
                        np.count_nonzero(occupied)
                    ),
                    "elapsed_seconds": (
                        time.monotonic() - start_time
                    ),
                }

                metrics.append(result)

                np.savez_compressed(
                    directory / f"seed-{seed}.npz",
                    labels=labels,
                    centers=centers,
                )

                print(
                    name,
                    f"k={k}",
                    f"seed={seed}",
                    f"loss={loss:.6f}",
                    f"iter={it}",
                    f"converged={converged}",
                    f'{result["elapsed_seconds"]:.1f}s',
                    flush=True
                )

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

            best = int(
                np.argmax(stability.mean(axis=1))
            )

            labels = partitions[best]

            representatives[(name, k)] = labels.copy()

            table, distributions, entropy = (
                topic_statistics(labels, k)
            )

            np.savez_compressed(
                directory / "representative.npz",
                labels=labels,
                manuscript_topic_counts=table,
                manuscript_topic_distributions=(
                    distributions
                ),
                manuscript_topic_entropy=entropy,
                effective_topic_count=np.exp(entropy),
            )

            clusters = []

            for c in range(k):

                members = np.flatnonzero(
                    table[:, c] > 0
                )

                order = members[
                    np.argsort(
                        distributions[members, c]
                    )[::-1]
                ]

                clusters.append({
                    "cluster": c,
                    "passages": int(
                        table[:, c].sum()
                    ),
                    "distinct_manuscripts": int(
                        len(members)
                    ),
                    "manuscript_balanced_mass": float(
                        distributions[:, c].sum()
                    ),
                    "representative_manuscripts": [
                        {
                            "manuscript_id":
                                records[i]["manuscript_id"],
                            "title":
                                records[i].get(
                                    "display_title",
                                    records[i]["title"]
                                ),
                            "passages":
                                int(table[i, c]),
                            "manuscript_fraction":
                                float(distributions[i, c]),
                        }
                        for i in order[:15]
                    ],
                })

            write_json(
                directory / "clusters.json",
                clusters
            )

            entry = {
                "weighting": name,
                "k": k,
                "representative_seed": SEEDS[best],
                "mean_pairwise_ari": float(
                    pairwise.mean()
                ),
                "minimum_pairwise_ari": float(
                    pairwise.min()
                ),
                "mean_effective_topics": float(
                    np.exp(entropy).mean()
                ),
                "median_effective_topics": float(
                    np.median(np.exp(entropy))
                ),
                "seed_metrics": metrics,
                "stability_matrix": stability.tolist(),
            }

            write_json(
                directory / "summary.json",
                entry
            )

            summary["conditions"].append(entry)

            print(
                "COMPLETED",
                name,
                f"k={k}",
                f"ARI={pairwise.mean():.4f}",
                flush=True
            )

summary["weighting_comparisons"] = [
    {
        "k": k,
        "adjusted_rand_index": float(
            adjusted_rand_score(
                representatives[("passage_balanced", k)],
                representatives[("manuscript_balanced", k)]
            )
        )
    }
    for k in RESOLUTIONS
]

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(OUT / "summary.json", summary)

print("\nWeighting comparisons:")

for r in summary["weighting_comparisons"]:
    print(r)

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
