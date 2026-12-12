#!/usr/bin/env python3

"""Similarity geometry and uniform-weight diversity spectra."""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np


BASE = Path("experiments/similarity-sensitive-geometry")

RUN = Path(
    "experiments/comprehensive-topic-geometry/embeddings/"
    "comprehensive-fulltext-geometry-v1/"
    "a57dfb4a3a984491/full"
)

MATRIX = RUN / "manuscript-embeddings.npz"
PREPROCESSING = RUN / "manuscript-clustering-v1/preprocessing.npz"

OUT = BASE / "results/similarity-geometry-v1"

THRESHOLDS = [0.85, 0.90, 0.925, 0.95, 0.975, 0.99]

BANDWIDTHS = np.logspace(-4, 1, 31)

QUANTILES = [
    0, 0.01, 0.05, 0.10, 0.25,
    0.50, 0.75, 0.90, 0.95, 0.99, 1
]

DUPLICATION_TOLERANCES = [
    1e-12, 1e-10, 1e-8, 1e-6, 1e-4
]


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)

    return digest.hexdigest()


def normalize(x):
    x = np.asarray(x, dtype=np.float64)

    norms = np.linalg.norm(x, axis=1, keepdims=True)

    if not np.all(np.isfinite(x)):
        raise ValueError("Nonfinite representation")

    if np.any(norms <= 1e-14):
        raise ValueError("Zero or near-zero representation")

    return x / norms


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "quantiles": {
            str(q): float(v)
            for q, v in zip(
                QUANTILES,
                np.quantile(values, QUANTILES)
            )
        }
    }


def effective_sample_size(weights):
    weights = np.asarray(weights, dtype=np.float64)

    return float(
        weights.sum() ** 2 / np.square(weights).sum()
    )


def diversity(z, p):
    p = np.asarray(p, dtype=np.float64)

    if np.any(p < 0):
        raise ValueError("Negative probabilities")

    if not np.isclose(p.sum(), 1):
        raise ValueError("Probabilities do not sum to one")

    support = p > 0
    ordinary = (z @ p)[support]
    ps = p[support]

    if np.any(ordinary <= 0):
        raise ValueError("Nonpositive ordinariness")

    return {
        "q0": float(np.sum(ps / ordinary)),
        "q1": float(np.exp(-np.sum(ps * np.log(ordinary)))),
        "q2": float(1 / np.dot(ps, ordinary)),
        "qinf": float(1 / ordinary.max())
    }


def analyze_representation(name, x, matrix_rows):
    print(f"\n{'=' * 70}")
    print(name)
    print(f"Population: {x.shape[0]}")
    print(f"Dimensions: {x.shape[1]}")

    n = x.shape[0]

    cosine = np.clip(x @ x.T, -1, 1)
    cosine = (cosine + cosine.T) / 2

    np.fill_diagonal(cosine, 1)

    distance = np.maximum(0, 1 - cosine)
    np.fill_diagonal(distance, 0)

    upper = np.triu_indices(n, k=1)

    pairwise = cosine[upper]
    pairwise_distance = distance[upper]

    neighbour_cosine = cosine.copy()
    np.fill_diagonal(neighbour_cosine, -np.inf)

    nearest_index = neighbour_cosine.argmax(axis=1)
    nearest_similarity = neighbour_cosine.max(axis=1)
    nearest_distance = 1 - nearest_similarity

    result = {
        "representation": name,
        "population": n,
        "dimensions": x.shape[1],
        "global_resultant_length": float(
            np.linalg.norm(x.mean(axis=0))
        ),
        "pairwise_cosine": describe(pairwise),
        "pairwise_distance": describe(pairwise_distance),
        "nearest_neighbour_cosine": describe(
            nearest_similarity
        ),
        "nearest_neighbour_distance": describe(
            nearest_distance
        ),
        "approximate_duplication": {},
        "threshold_neighbourhoods": {},
        "diversity_spectrum": []
    }

    for tolerance in DUPLICATION_TOLERANCES:
        result["approximate_duplication"][str(tolerance)] = {
            "pairs": int(
                np.count_nonzero(
                    pairwise_distance <= tolerance
                )
            ),
            "manuscripts_with_neighbour": int(
                np.count_nonzero(
                    nearest_distance <= tolerance
                )
            )
        }

    print("\nPairwise cosine quantiles:")

    for q, value in result[
        "pairwise_cosine"
    ]["quantiles"].items():
        print(f"  {float(q):6.2%}: {value:.9f}")

    print("\nNearest-neighbour cosine quantiles:")

    for q, value in result[
        "nearest_neighbour_cosine"
    ]["quantiles"].items():
        print(f"  {float(q):6.2%}: {value:.9f}")

    print("\nApproximate geometric duplication:")

    for tolerance, counts in result[
        "approximate_duplication"
    ].items():
        print(
            f"  tolerance={tolerance:>8s}"
            f"  pairs={counts['pairs']:6d}"
            f"  manuscripts="
            f"{counts['manuscripts_with_neighbour']:6d}"
        )

    print("\nThreshold neighbourhood statistics:")
    print(
        f"{'threshold':>10s}"
        f"{'mean size':>12s}"
        f"{'median':>10s}"
        f"{'max':>8s}"
        f"{'sum weights':>14s}"
        f"{'ESS':>12s}"
    )

    for threshold in THRESHOLDS:
        adjacency = cosine >= threshold

        # Self-membership is deliberately retained.
        counts = adjacency.sum(axis=1)
        weights = 1 / counts.astype(np.float64)

        entry = {
            "neighbourhood_size": describe(counts),
            "isolated_manuscripts": int(
                np.count_nonzero(counts == 1)
            ),
            "sum_inverse_neighbourhood_weights": float(
                weights.sum()
            ),
            "effective_sample_size": effective_sample_size(
                weights
            )
        }

        result["threshold_neighbourhoods"][
            str(threshold)
        ] = entry

        print(
            f"{threshold:10.3f}"
            f"{counts.mean():12.3f}"
            f"{np.median(counts):10.1f}"
            f"{counts.max():8d}"
            f"{weights.sum():14.3f}"
            f"{entry['effective_sample_size']:12.3f}"
        )

    p = np.full(n, 1 / n, dtype=np.float64)

    print("\nUniform-weight diversity spectrum:")

    print(
        f"{'bandwidth':>12s}"
        f"{'q=0':>12s}"
        f"{'q=1':>12s}"
        f"{'q=2':>12s}"
        f"{'q=inf':>12s}"
    )

    for h in BANDWIDTHS:
        z = np.exp(-distance / h)
        np.fill_diagonal(z, 1)

        values = diversity(z, p)

        result["diversity_spectrum"].append({
            "bandwidth": float(h),
            **values
        })

        print(
            f"{h:12.6f}"
            f"{values['q0']:12.4f}"
            f"{values['q1']:12.4f}"
            f"{values['q2']:12.4f}"
            f"{values['qinf']:12.4f}"
        )

        if not (
            values["q0"] + 1e-8 >= values["q1"]
            and values["q1"] + 1e-8 >= values["q2"]
            and values["q2"] + 1e-8 >= values["qinf"]
        ):
            raise AssertionError(
                "Diversity order monotonicity violated"
            )

        if any(
            v < 1 - 1e-8 or v > n + 1e-8
            for v in values.values()
        ):
            raise AssertionError(
                "Diversity outside expected bounds"
            )

    # Diversity must be nonincreasing as bandwidth grows.
    for order in ("q0", "q1", "q2", "qinf"):
        spectrum = np.array([
            row[order]
            for row in result["diversity_spectrum"]
        ])

        if np.any(np.diff(spectrum) > 1e-8):
            raise AssertionError(
                f"Bandwidth monotonicity violated: {order}"
            )

    destination = OUT / name
    destination.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        destination / "geometry.npz",
        matrix_rows=matrix_rows,
        vectors=x,
        cosine=cosine,
        distance=distance,
        nearest_index=nearest_index,
        nearest_matrix_row=matrix_rows[nearest_index],
        nearest_similarity=nearest_similarity
    )

    (destination / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )

    return result


def main():
    start = time.monotonic()

    OUT.mkdir(parents=True, exist_ok=True)

    with np.load(MATRIX, allow_pickle=False) as data:
        original = data["normalized_mean"].astype(
            np.float64
        )

    with np.load(
        PREPROCESSING, allow_pickle=False
    ) as data:
        rows = data["matrix_rows"].copy()
        global_mean = data["global_mean"].copy()
        pca_mean = data["pca_mean"].copy()
        components = data["pca_components"].copy()

    assert original.shape == (1419, 768)
    assert rows.shape == (1414,)
    assert np.unique(rows).size == 1414
    assert rows.min() >= 0
    assert rows.max() < len(original)
    assert components.shape == (200, 768)

    selected = original[rows]

    r1 = normalize(selected)

    r2 = normalize(selected - global_mean)

    # The saved PCA mean should correspond to either
    # the original selected population or its centred
    # representation. Identify the fitting convention
    # rather than silently subtracting the mean twice.
    centred = selected - global_mean

    raw_mean_error = np.linalg.norm(
        selected.mean(axis=0) - pca_mean
    )

    centred_mean_error = np.linalg.norm(
        centred.mean(axis=0) - pca_mean
    )

    print("PCA preprocessing diagnostics:")
    print(f"Raw mean error:      {raw_mean_error:.12g}")
    print(f"Centred mean error:  {centred_mean_error:.12g}")

    if min(raw_mean_error, centred_mean_error) > 1e-5:
        raise ValueError(
            "Saved PCA mean does not match either "
            "expected fitting convention"
        )

    if raw_mean_error <= centred_mean_error:
        pca_input = selected
        pca_convention = "raw-selected-vectors"
    else:
        pca_input = centred
        pca_convention = "globally-centred-vectors"

    r3 = normalize(
        (pca_input - pca_mean) @ components.T
    )

    results = {}

    for name, vectors in (
        ("R1-original", r1),
        ("R2-centred", r2),
        ("R3-pca200", r3)
    ):
        results[name] = analyze_representation(
            name, vectors, rows
        )

    summary = {
        "experiment": "similarity-geometry-v1",
        "population": len(rows),
        "original_population": len(original),
        "inputs": {
            str(MATRIX): sha256(MATRIX),
            str(PREPROCESSING): sha256(PREPROCESSING)
        },
        "pca_convention": pca_convention,
        "pca_raw_mean_error": float(raw_mean_error),
        "pca_centred_mean_error": float(
            centred_mean_error
        ),
        "thresholds": THRESHOLDS,
        "bandwidths": BANDWIDTHS.tolist(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "elapsed_seconds": time.monotonic() - start,
        "representations": results
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
        + "\n"
    )

    print(f"\nResults: {OUT}")
    print(
        f"Elapsed: {summary['elapsed_seconds']:.2f} seconds"
    )


if __name__ == "__main__":
    main()
