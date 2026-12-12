#!/usr/bin/env python3

import json
import time
from pathlib import Path
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

SOURCE = RUN / "passage-clustering-v1"
DIVERSITY = RUN / "thematic-diversity-v1"
META = RUN / "corrected-metadata-v1"
MATCHED = RUN / "matched-passage-dispersion-v1"
OUT = RUN / "thematic-invariance-v1"

OUT.mkdir(parents=True, exist_ok=True)

WEIGHTINGS = (
    "passage_balanced",
    "manuscript_balanced",
)

RESOLUTIONS = (25, 50, 100, 200, 400)
BUDGETS = (5, 10, 20, 50, 100)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)

def rho(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or np.ptp(x) == 0
        or np.ptp(y) == 0
    ):
        return None

    return float(spearmanr(x, y).statistic)

def partial_spearman(x, y, z):

    a = rho(x, y)
    b = rho(x, z)
    c = rho(y, z)

    if any(v is None for v in (a, b, c)):
        return None

    denominator = np.sqrt(
        (1 - b*b) * (1 - c*c)
    )

    if denominator < 1e-12:
        return None

    return float((a - b*c) / denominator)

def normalize_rows(x):

    norms = np.linalg.norm(
        x, axis=1, keepdims=True
    )

    assert np.all(norms > 0)

    return x / norms

def agreement(x, y):

    x = np.asarray(x)
    y = np.asarray(y)

    return {
        "n": int(len(x)),
        "spearman_rho": rho(x, y),
        "mean_absolute_difference": float(
            np.mean(np.abs(x - y))
        ),
        "median_absolute_difference": float(
            np.median(np.abs(x - y))
        ),
        "mean_signed_difference": float(
            np.mean(y - x)
        ),
    }

def nearest_neighbours(matrix, n=10):

    M = matrix.copy()
    np.fill_diagonal(M, -np.inf)

    return np.argsort(
        -M,
        axis=1,
        kind="stable",
    )[:, :n]

def neighbourhood_agreement(a, b):

    scores = [
        len(set(x) & set(y)) / len(x)
        for x, y in zip(a, b)
    ]

    return {
        "mean_overlap": float(np.mean(scores)),
        "median_overlap": float(np.median(scores)),
        "q05": float(np.quantile(scores, .05)),
        "q95": float(np.quantile(scores, .95)),
    }

started = time.monotonic()

records = read_json(
    SOURCE / "manuscripts.json"
)

index = [
    r for r in read_json(
        META / "manuscript-index.json"
    )
    if r["source_status"] == "fulltext_candidate"
]

ids = [r["manuscript_id"] for r in records]

assert ids == [
    r["manuscript_id"] for r in index
]

n = len(ids)
assert n == 1414

upper = np.triu_indices(n, k=1)

matrix_rows = np.asarray([
    r["matrix_row"] for r in index
])

lengths = np.asarray([
    r["source_tokens"] for r in index
])

with np.load(
    RUN / "manuscript-embeddings.npz",
    allow_pickle=False,
) as data:

    X = data["normalized_mean"][matrix_rows]

X = normalize_rows(
    X.astype(np.float64)
)

raw = X @ X.T
raw_pairs = raw[upper]
raw_neighbours = nearest_neighbours(raw)

matched_dispersion = {
    r["manuscript_id"]: r
    for r in read_json(
        MATCHED / "manuscripts.json"
    )
}

conditions = {}

summary = {
    "version": "thematic-invariance-v1",
    "manuscripts": n,
    "manuscript_pairs": len(raw_pairs),
    "conditions": [],
    "cross_weighting": [],
    "cross_resolution": [],
}

with threadpool_limits(limits=4):

    for weighting in WEIGHTINGS:

        for k in RESOLUTIONS:

            path = SOURCE / weighting / f"k{k}"

            with np.load(
                path / "representative.npz",
                allow_pickle=False,
            ) as data:

                P = data[
                    "manuscript_topic_distributions"
                ].astype(np.float64)

            assert P.shape == (n, k)
            assert np.allclose(P.sum(axis=1), 1)

            A = P @ P.T

            Q = normalize_rows(P)
            B = Q @ Q.T

            rows = read_json(
                DIVERSITY / weighting / f"k{k}"
                / "manuscript-diversity.json"
            )

            assert [
                r["manuscript_id"] for r in rows
            ] == ids

            effective = np.asarray([
                r["effective_topics"] for r in rows
            ])

            neighbours = nearest_neighbours(B)

            condition = {
                "weighting": weighting,
                "k": k,
                "rows": rows,
                "effective": effective,
                "overlap_pairs": A[upper],
                "cosine_pairs": B[upper],
                "neighbours": neighbours,
            }

            conditions[(weighting, k)] = condition

            entry = {
                "weighting": weighting,
                "k": k,
                "overlap_vs_raw_cosine": rho(
                    A[upper], raw_pairs
                ),
                "topic_cosine_vs_raw_cosine": rho(
                    B[upper], raw_pairs
                ),
                "raw_neighbour_agreement":
                    neighbourhood_agreement(
                        neighbours,
                        raw_neighbours,
                    ),
                "matched_dispersion": {},
            }

            for budget in BUDGETS:

                key = str(budget)

                T, D, L = [], [], []

                for i, row in enumerate(rows):

                    matched = row["matched"].get(key)

                    d = matched_dispersion.get(
                        ids[i], {}
                    ).get(
                        "matched_dispersion", {}
                    ).get(key)

                    if matched is None or d is None:
                        continue

                    T.append(
                        matched["mean_effective_topics"]
                    )

                    D.append(d["mean"])
                    L.append(lengths[i])

                if len(T) < 3:
                    continue

                entry["matched_dispersion"][key] = {
                    "n": len(T),
                    "diversity_vs_dispersion":
                        rho(T, D),
                    "diversity_vs_length":
                        rho(T, L),
                    "dispersion_vs_length":
                        rho(D, L),
                    "diversity_vs_dispersion_controlling_length":
                        partial_spearman(T, D, L),
                }

            summary["conditions"].append(entry)

            print(
                f"{weighting:22s} k={k:3d}",
                f'geometry rho='
                f'{entry["topic_cosine_vs_raw_cosine"]:.4f}',
                flush=True,
            )

def compare(a, b):

    result = {
        "full_effective_topics": agreement(
            a["effective"],
            b["effective"],
        ),
        "overlap_matrix_rho": rho(
            a["overlap_pairs"],
            b["overlap_pairs"],
        ),
        "topic_cosine_matrix_rho": rho(
            a["cosine_pairs"],
            b["cosine_pairs"],
        ),
        "neighbourhood_agreement":
            neighbourhood_agreement(
                a["neighbours"],
                b["neighbours"],
            ),
        "matched": {},
    }

    for budget in BUDGETS:

        key = str(budget)
        x, y = [], []

        for ra, rb in zip(a["rows"], b["rows"]):

            ma = ra["matched"].get(key)
            mb = rb["matched"].get(key)

            if ma is None or mb is None:
                continue

            x.append(ma["mean_effective_topics"])
            y.append(mb["mean_effective_topics"])

        if x:
            result["matched"][key] = agreement(x, y)

    return result

for k in RESOLUTIONS:

    a = conditions[("passage_balanced", k)]
    b = conditions[("manuscript_balanced", k)]

    summary["cross_weighting"].append({
        "k": k,
        **compare(a, b),
    })

for weighting in WEIGHTINGS:

    for ka, kb in combinations(RESOLUTIONS, 2):

        a = conditions[(weighting, ka)]
        b = conditions[(weighting, kb)]

        summary["cross_resolution"].append({
            "weighting": weighting,
            "coarse_k": ka,
            "fine_k": kb,
            **compare(a, b),
        })

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(
    OUT / "summary.json",
    summary,
)

print("\nCross-weighting agreement:")

print(
    f'{"K":>5}'
    f'{"Diversity rho":>16}'
    f'{"Diversity MAE":>16}'
    f'{"Overlap rho":>14}'
    f'{"Cosine rho":>14}'
    f'{"Top10 overlap":>16}'
)

for r in summary["cross_weighting"]:

    m = r["matched"]["20"]

    print(
        f'{r["k"]:5d}'
        f'{m["spearman_rho"]:16.4f}'
        f'{m["mean_absolute_difference"]:16.4f}'
        f'{r["overlap_matrix_rho"]:14.4f}'
        f'{r["topic_cosine_matrix_rho"]:14.4f}'
        f'{r["neighbourhood_agreement"]["mean_overlap"]:16.4f}'
    )

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
