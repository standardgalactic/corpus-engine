#!/usr/bin/env python3

"""Spectral magnitude and kernel-conditioning analysis."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

BASE = Path("experiments/similarity-sensitive-geometry")
SOURCE = BASE / "results/similarity-geometry-v1"
OUT = BASE / "results/magnitude-v1"

NAMES = [
    "R1-original",
    "R2-centred",
    "R3-pca200"
]

GRID = np.logspace(-4, 1, 31)

RIDGES = [1e-10, 1e-8, 1e-6, 1e-4]
RELATIVE_TOLERANCES = [1e-14, 1e-12, 1e-10, 1e-8]

OUT.mkdir(parents=True, exist_ok=True)


def weight_statistics(z, w):
    n = len(w)

    residual = z @ w - 1

    negative = w < -1e-10

    return {
        "magnitude": float(w.sum()),
        "negative_weight_count": int(negative.sum()),
        "negative_weight_mass": float(
            -w[w < 0].sum()
        ),
        "absolute_weight_mass": float(np.abs(w).sum()),
        "minimum_weight": float(w.min()),
        "maximum_weight": float(w.max()),
        "residual_rms": float(
            np.linalg.norm(residual) / np.sqrt(n)
        ),
        "residual_max": float(np.abs(residual).max())
    }


def analyze_kernel(z):
    n = len(z)

    eigenvalues, eigenvectors = eigh(
        z,
        check_finite=False,
        driver="evd"
    )

    largest = float(eigenvalues[-1])
    smallest = float(eigenvalues[0])

    projection = eigenvectors.T @ np.ones(n)

    uniform_diversity = float(n * n / z.sum())

    result = {
        "uniform_q2": uniform_diversity,
        "minimum_eigenvalue": smallest,
        "maximum_eigenvalue": largest,
        "negative_eigenvalues": int(
            np.count_nonzero(eigenvalues < 0)
        ),
        "materially_negative_eigenvalues": int(
            np.count_nonzero(
                eigenvalues < -1e-12 * largest
            )
        ),
        "spectral_rank": {},
        "pseudoinverse": {},
        "ridge": {}
    }

    if result["materially_negative_eigenvalues"]:
        raise ValueError("Materially indefinite kernel")

    weights = {}

    for tolerance in RELATIVE_TOLERANCES:
        cutoff = tolerance * largest

        keep = eigenvalues > cutoff

        rank = int(keep.sum())

        w = eigenvectors[:, keep] @ (
            projection[keep] / eigenvalues[keep]
        )

        entry = weight_statistics(z, w)

        entry["rank"] = rank
        entry["cutoff"] = float(cutoff)

        entry["retained_condition_number"] = float(
            largest / eigenvalues[keep].min()
        )

        entry["discarded_rhs_fraction"] = float(
            np.linalg.norm(projection[~keep])
            / np.sqrt(n)
        )

        result["spectral_rank"][str(tolerance)] = rank

        result["pseudoinverse"][str(tolerance)] = entry

        weights[f"pinv_{tolerance}"] = w

    for alpha in RIDGES:
        denominator = eigenvalues + alpha

        if denominator.min() <= 0:
            raise ValueError(
                f"Nonpositive ridge denominator: {alpha}"
            )

        w = eigenvectors @ (
            projection / denominator
        )

        entry = weight_statistics(z, w)

        entry["regularized_condition_number"] = float(
            denominator.max() / denominator.min()
        )

        entry["regularized_residual_rms"] = float(
            np.linalg.norm(z @ w + alpha * w - 1)
            / np.sqrt(n)
        )

        result["ridge"][str(alpha)] = entry

        weights[f"ridge_{alpha}"] = w

    return result, weights


def main():
    start = time.monotonic()

    summary = {
        "experiment": "magnitude-v1",
        "bandwidth_grid": GRID.tolist(),
        "ridge_parameters": RIDGES,
        "relative_tolerances": RELATIVE_TOLERANCES,
        "representations": {}
    }

    for name in NAMES:
        path = SOURCE / name / "geometry.npz"

        with np.load(path, allow_pickle=False) as data:
            distance = data["distance"]
            rows = data["matrix_rows"]

        assert distance.shape == (1414, 1414)

        upper = np.triu_indices(len(rows), k=1)

        scale = float(np.median(distance[upper]))

        # Evaluate both absolute and median-normalized
        # bandwidths. Preserve their distinction.
        conditions = {
            "absolute": 1.0,
            "pairwise_median": scale
        }

        destination = OUT / name
        destination.mkdir(parents=True, exist_ok=True)

        rep = {
            "population": len(rows),
            "median_pairwise_distance": scale,
            "conditions": {}
        }

        with path.open("rb") as f:
            rep["input_sha256"] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()

        for condition, factor in conditions.items():
            print(f"\n{name}: {condition}", flush=True)

            print(
                f"{'grid':>10}"
                f"{'uniform':>12}"
                f"{'magnitude':>14}"
                f"{'rank':>8}"
                f"{'negative':>10}"
                f"{'residual':>12}",
                flush=True
            )

            spectrum = []
            all_weights = {}

            for i, grid_value in enumerate(GRID):
                h = float(grid_value * factor)

                z = np.exp(-distance / h)
                np.fill_diagonal(z, 1)

                result, weights = analyze_kernel(z)

                result["grid_value"] = float(grid_value)
                result["bandwidth"] = h

                spectrum.append(result)

                for key, w in weights.items():
                    all_weights[f"{i:02d}_{key}"] = w

                entry = result["pseudoinverse"]["1e-12"]

                print(
                    f"{grid_value:10.5g}"
                    f"{result['uniform_q2']:12.4f}"
                    f"{entry['magnitude']:14.4f}"
                    f"{entry['rank']:8d}"
                    f"{entry['negative_weight_count']:10d}"
                    f"{entry['residual_rms']:12.3e}",
                    flush=True
                )

            rep["conditions"][condition] = spectrum

            np.savez_compressed(
                destination / f"{condition}-weights.npz",
                matrix_rows=rows,
                **all_weights
            )

            (destination / f"{condition}-summary.json").write_text(
                json.dumps(
                    spectrum,
                    indent=2,
                    allow_nan=False
                ) + "\n"
            )

        summary["representations"][name] = rep

    summary["elapsed_seconds"] = time.monotonic() - start

    (OUT / "summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    print(f"\nResults: {OUT}")
    print(f"Elapsed: {summary['elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()
