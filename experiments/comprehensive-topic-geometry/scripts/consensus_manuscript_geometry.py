#!/usr/bin/env python3

import json
import hashlib
import time
from pathlib import Path
from itertools import combinations

import numpy as np

from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

META = RUN / "corrected-metadata-v1"
SOURCE = RUN / "manuscript-clustering-v1"
OUT = RUN / "consensus-manuscript-geometry-v1"

OUT.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = (10, 20, 30, 50, 75, 100)

SEEDS = (42, 137, 271, 577, 997)

GEOMETRIES = (
    "raw",
    "centered_normalized",
    "centered_pca200_normalized",
)

ALGORITHMS = (
    "euclidean",
    "spherical",
)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    tmp.replace(path)

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def describe(values):

    x = np.asarray(values, dtype=np.float64)

    if not len(x):
        return None

    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "q05": float(np.quantile(x, .05)),
        "q25": float(np.quantile(x, .25)),
        "median": float(np.median(x)),
        "q75": float(np.quantile(x, .75)),
        "q95": float(np.quantile(x, .95)),
        "max": float(x.max()),
    }

manifest = read_json(
    META / "migration-manifest.json"
)

source_summary = read_json(
    SOURCE / "summary.json"
)

matrix_path = RUN / "manuscript-embeddings.npz"
index_path = META / "manuscript-index.json"

assert sha256(matrix_path) == (
    manifest["original_matrix_sha256"]
)

assert sha256(index_path) == (
    manifest["corrected_index_sha256"]
)

assert source_summary["matrix_sha256"] == (
    manifest["original_matrix_sha256"]
)

assert source_summary["index_sha256"] == (
    manifest["corrected_index_sha256"]
)

records = [
    r for r in read_json(index_path)
    if r["source_status"] == "fulltext_candidate"
]

previous = read_json(
    SOURCE / "manuscripts.json"
)

assert [
    r["manuscript_id"] for r in records
] == [
    r["manuscript_id"] for r in previous
]

rows = np.array([
    r["matrix_row"] for r in records
])

with np.load(matrix_path, allow_pickle=False) as data:

    X = data["normalized_mean"][rows].astype(
        np.float64
    )

X /= np.linalg.norm(X, axis=1, keepdims=True)

n = len(X)

assert n == 1414

upper = np.triu_indices(n, k=1)

summary = {
    "version": "consensus-manuscript-geometry-v1",
    "matrix_sha256": manifest["original_matrix_sha256"],
    "index_sha256": manifest["corrected_index_sha256"],
    "source_clustering_summary_sha256": sha256(
        SOURCE / "summary.json"
    ),
    "manuscripts": n,
    "resolutions": list(RESOLUTIONS),
    "partitions_per_resolution": 30,
    "conditions": {},
}

consensus_labels = {}

started = time.monotonic()

with threadpool_limits(limits=4):

    for k in RESOLUTIONS:

        directory = OUT / f"k{k}"
        directory.mkdir(parents=True, exist_ok=True)

        C = np.zeros((n, n), dtype=np.float64)

        partitions = []
        provenance = []

        for geometry in GEOMETRIES:

            for algorithm in ALGORITHMS:

                for seed in SEEDS:

                    path = (
                        SOURCE / geometry / algorithm
                        / f"k{k}" / f"seed-{seed}.npz"
                    )

                    with np.load(
                        path, allow_pickle=False
                    ) as data:

                        labels = data["labels"]

                    assert labels.shape == (n,)
                    assert np.all(labels >= 0)
                    assert np.all(labels < k)

                    C += (
                        labels[:, None] == labels[None, :]
                    )

                    partitions.append(labels.copy())

                    provenance.append({
                        "geometry": geometry,
                        "algorithm": algorithm,
                        "seed": seed,
                        "path": str(path),
                        "sha256": sha256(path),
                    })

        C /= len(partitions)

        assert len(partitions) == 30
        assert np.allclose(C, C.T)
        assert np.allclose(np.diag(C), 1)
        assert np.all((C >= 0) & (C <= 1))

        # Average-linkage clustering of the
        # consensus dissimilarity matrix.

        D = 1 - C

        np.fill_diagonal(D, 0)

        Z = linkage(
            squareform(D, checks=True),
            method="average",
        )

        labels = cut_tree(
            Z, n_clusters=[k]
        ).ravel()

        assert len(np.unique(labels)) == k

        consensus_labels[k] = labels.copy()

        agreements = [
            float(adjusted_rand_score(labels, p))
            for p in partitions
        ]

        clusters = []
        membership = []

        for c in range(k):

            members = np.flatnonzero(labels == c)

            assert len(members)

            block = C[np.ix_(members, members)]

            if len(members) > 1:

                within = (
                    block.sum(axis=1) - 1
                ) / (len(members) - 1)

            else:

                within = np.full(1, np.nan)

            alternatives = []

            for other in range(k):

                if other == c:
                    continue

                target = np.flatnonzero(
                    labels == other
                )

                alternatives.append(
                    C[np.ix_(members, target)].mean(
                        axis=1
                    )
                )

            strongest_alternative = np.max(
                np.stack(alternatives),
                axis=0,
            )

            margin = within - strongest_alternative

            order = np.argsort(
                np.nan_to_num(margin, nan=-1)
            )[::-1]

            centroid = X[members].mean(axis=0)

            norm = np.linalg.norm(centroid)

            if norm > 0:
                centroid /= norm

            geometric_scores = X[members] @ centroid

            geometric_order = np.argsort(
                geometric_scores
            )[::-1]

            def member_record(j):

                i = members[j]
                r = records[i]

                return {
                    "manuscript_id": r["manuscript_id"],
                    "title": r.get(
                        "display_title", r["title"]
                    ),
                    "date": r.get("date"),
                    "cluster": int(c),
                    "within_consensus": (
                        float(within[j])
                        if np.isfinite(within[j])
                        else None
                    ),
                    "strongest_alternative": float(
                        strongest_alternative[j]
                    ),
                    "consensus_margin": (
                        float(margin[j])
                        if np.isfinite(margin[j])
                        else None
                    ),
                    "centroid_cosine": float(
                        geometric_scores[j]
                    ),
                }

            for j in range(len(members)):
                membership.append(member_record(j))

            clusters.append({
                "cluster": int(c),
                "size": int(len(members)),
                "within_consensus": describe(
                    within[np.isfinite(within)]
                ),
                "consensus_margin": describe(
                    margin[np.isfinite(margin)]
                ),
                "stable_core": [
                    member_record(j)
                    for j in order[:10]
                    if np.isfinite(margin[j])
                ],
                "geometric_representatives": [
                    member_record(j)
                    for j in geometric_order[:10]
                ],
            })

        valid = [
            r for r in membership
            if r["consensus_margin"] is not None
        ]

        ambiguous = sorted(
            valid,
            key=lambda r: r["consensus_margin"]
        )

        pair_values = C[upper]

        entry = {
            "k": k,
            "partitions": len(partitions),
            "consensus_to_partition_ari": describe(
                agreements
            ),
            "raw_cosine_silhouette": float(
                silhouette_score(
                    X, labels, metric="cosine"
                )
            ),
            "consensus_silhouette": float(
                silhouette_score(
                    D, labels, metric="precomputed"
                )
            ),
            "pairwise_coassignment": describe(
                pair_values
            ),
            "fraction_pairs_never_coassigned": float(
                np.mean(pair_values == 0)
            ),
            "fraction_pairs_always_coassigned": float(
                np.mean(pair_values == 1)
            ),
            "fraction_pairs_coassigned_at_least_80pct":
                float(np.mean(pair_values >= .8)),
            "membership_margin": describe([
                r["consensus_margin"] for r in valid
            ]),
            "negative_margin_manuscripts": sum(
                r["consensus_margin"] < 0
                for r in valid
            ),
            "singleton_clusters": sum(
                c["size"] == 1 for c in clusters
            ),
            "cluster_sizes": sorted(
                [c["size"] for c in clusters],
                reverse=True
            ),
        }

        np.savez_compressed(
            directory / "consensus.npz",
            coassignment=C.astype(np.float32),
            labels=labels,
            linkage=Z,
            matrix_rows=rows,
        )

        write_json(
            directory / "partition-provenance.json",
            provenance
        )

        write_json(
            directory / "clusters.json",
            clusters
        )

        write_json(
            directory / "membership.json",
            membership
        )

        write_json(
            directory / "ambiguous-memberships.json",
            ambiguous[:50]
        )

        write_json(
            directory / "summary.json",
            entry
        )

        summary["conditions"][str(k)] = entry

        print(
            f"k={k:3d}",
            f"ARI={np.mean(agreements):.4f}",
            f"raw-sil={entry['raw_cosine_silhouette']:.4f}",
            f"consensus-sil={entry['consensus_silhouette']:.4f}",
            f"ambiguous={entry['negative_margin_manuscripts']}",
            f"singletons={entry['singleton_clusters']}",
            flush=True,
        )

# Cross-resolution persistence.

cross_resolution = []

for a, b in combinations(RESOLUTIONS, 2):

    A = consensus_labels[a]
    B = consensus_labels[b]

    table = np.zeros((a, b), dtype=np.int64)

    np.add.at(table, (A, B), 1)

    # Fraction of fine-resolution memberships
    # contained within their dominant coarse cluster.

    containment = float(
        table.max(axis=0).sum() / n
    )

    cross_resolution.append({
        "coarse_k": a,
        "fine_k": b,
        "adjusted_rand_index": float(
            adjusted_rand_score(A, B)
        ),
        "fine_to_coarse_containment": containment,
        "contingency_table": table.tolist(),
    })

write_json(
    OUT / "cross-resolution.json",
    cross_resolution
)

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(OUT / "summary.json", summary)

print("\nCross-resolution containment:")

for r in cross_resolution:

    print(
        f'{r["coarse_k"]:3d} -> {r["fine_k"]:3d}',
        f'ARI={r["adjusted_rand_index"]:.4f}',
        f'containment={r["fine_to_coarse_containment"]:.4f}'
    )

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
