#!/usr/bin/env python3

"""Compare diversity under global and local distance normalization."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analyze_similarity_geometry import diversity

BASE = Path("experiments/similarity-sensitive-geometry")
SOURCE = BASE / "results/similarity-geometry-v1"
OUT = BASE / "results/scale-normalization-v1"

NAMES = [
    "R1-original",
    "R2-centred",
    "R3-pca200"
]

GRID = np.logspace(-4, 1, 31)

OUT.mkdir(parents=True, exist_ok=True)

results = {}
pairwise_distances = {}
nearest_indices = {}
matrix_rows = None

for name in NAMES:
    path = SOURCE / name / "geometry.npz"

    with np.load(path, allow_pickle=False) as data:
        d = data["distance"]
        rows = data["matrix_rows"]
        nearest = data["nearest_index"]

    n = len(rows)

    if matrix_rows is None:
        matrix_rows = rows.copy()
    elif not np.array_equal(matrix_rows, rows):
        raise ValueError("Population alignment failure")

    upper = np.triu_indices(n, k=1)
    pairs = d[upper]

    nearest_d = d[np.arange(n), nearest]

    pairwise_distances[name] = pairs
    nearest_indices[name] = nearest

    scales = {
        "pairwise_median": float(np.median(pairs)),
        "pairwise_mean": float(np.mean(pairs)),
        "nearest_median": float(np.median(nearest_d))
    }

    if any(s <= 0 for s in scales.values()):
        raise ValueError("Nonpositive normalization scale")

    p = np.full(n, 1 / n)

    result = {
        "scales": scales,
        "spectra": {},
        "near_duplicate_pairs": []
    }

    print(f"\n{name}")

    for key, value in scales.items():
        print(f"  {key:24s} {value:.12g}")

    mask = pairs <= 1e-6

    for i, j, distance in zip(
        upper[0][mask],
        upper[1][mask],
        pairs[mask]
    ):
        result["near_duplicate_pairs"].append({
            "index_a": int(i),
            "index_b": int(j),
            "matrix_row_a": int(rows[i]),
            "matrix_row_b": int(rows[j]),
            "distance": float(distance)
        })

    print("Near-duplicate pairs:")

    for entry in result["near_duplicate_pairs"]:
        print(entry)

    for scale_name, scale in scales.items():
        spectrum = []

        for lam in GRID:
            h = float(lam * scale)

            z = np.exp(-d / h)
            np.fill_diagonal(z, 1)

            spectrum.append({
                "lambda": float(lam),
                "bandwidth": h,
                **diversity(z, p)
            })

        result["spectra"][scale_name] = spectrum

    results[name] = result

comparisons = []

for i, a in enumerate(NAMES):
    for b in NAMES[i + 1:]:
        da = pairwise_distances[a]
        db = pairwise_distances[b]

        rho = spearmanr(da, db).statistic

        na = da / np.median(da)
        nb = db / np.median(db)

        comparison = {
            "a": a,
            "b": b,
            "pairwise_distance_spearman": float(rho),
            "normalized_distance_mae": float(
                np.mean(np.abs(na - nb))
            ),
            "nearest_neighbour_identity_agreement": float(
                np.mean(
                    nearest_indices[a] == nearest_indices[b]
                )
            ),
            "spectrum_discrepancies": {}
        }

        for scale_name in results[a]["scales"]:
            entry = {}

            for q in ("q0", "q1", "q2", "qinf"):
                va = np.array([
                    r[q] for r in
                    results[a]["spectra"][scale_name]
                ])

                vb = np.array([
                    r[q] for r in
                    results[b]["spectra"][scale_name]
                ])

                entry[q] = {
                    "mean_absolute_log_ratio": float(
                        np.mean(np.abs(np.log(va / vb)))
                    ),
                    "max_fold_difference": float(
                        np.exp(
                            np.max(np.abs(np.log(va / vb)))
                        )
                    )
                }

            comparison["spectrum_discrepancies"][
                scale_name
            ] = entry

        comparisons.append(comparison)

print("\nCross-representation comparisons:")

for c in comparisons:
    print(
        c["a"], c["b"],
        "rho=", round(c["pairwise_distance_spearman"], 6),
        "normalized MAE=",
        round(c["normalized_distance_mae"], 6),
        "nearest agreement=",
        round(c["nearest_neighbour_identity_agreement"], 6)
    )

for scale_name in results[NAMES[0]]["scales"]:
    print(f"\nNormalization: {scale_name}")

    print(
        f"{'Lambda':>12}"
        f"{'R1 q0':>12}"
        f"{'R2 q0':>12}"
        f"{'R3 q0':>12}"
        f"{'R1 q2':>12}"
        f"{'R2 q2':>12}"
        f"{'R3 q2':>12}"
    )

    for i, lam in enumerate(GRID):
        entries = [
            results[name]["spectra"][scale_name][i]
            for name in NAMES
        ]

        print(
            f"{lam:12.6f}"
            + "".join(
                f"{entry[q]:12.3f}"
                for q in ("q0", "q2")
                for entry in entries
            )
        )

summary = {
    "experiment": "scale-normalization-v1",
    "population": len(matrix_rows),
    "representations": results,
    "comparisons": comparisons,
    "input_sha256": {
        name: hashlib.file_digest(
            (SOURCE / name / "geometry.npz").open("rb"),
            "sha256"
        ).hexdigest()
        for name in NAMES
    }
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
)

print(f"\nResults: {OUT}")
