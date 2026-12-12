#!/usr/bin/env python3

import json
import re
import time
import hashlib
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.special import xlogy

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

SOURCE = RUN / "passage-clustering-v1"
META = RUN / "corrected-metadata-v1"
OUT = RUN / "chronological-geometry-v1"

OUT.mkdir(parents=True, exist_ok=True)

WEIGHTINGS = (
    "passage_balanced",
    "manuscript_balanced",
)

RESOLUTIONS = (25, 50, 100, 200, 400)

SCALES = (
    "month",
    "quarter",
    "year",
)

BUDGETS = (5, 10, 20, 50, 100)
REPLICATES = 200

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )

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

def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()

def entropy(p, axis=-1):
    return -np.sum(xlogy(p, p), axis=axis)

def js_divergence(p, q):

    midpoint = (p + q) / 2

    result = (
        entropy(midpoint)
        - (entropy(p) + entropy(q)) / 2
    )

    return float(max(0, result))

def describe(x):

    x = np.asarray(x, dtype=np.float64)

    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "median": float(np.median(x)),
        "q05": float(np.quantile(x, .05)),
        "q95": float(np.quantile(x, .95)),
    }

def parse_date(value, precision):

    if not isinstance(value, str):
        return None

    match = re.match(
        r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?",
        value,
    )

    if not match:
        return None

    year, month, day = match.groups()

    year = int(year)
    month = int(month) if month else None
    day = int(day) if day else None

    precision = str(precision or "").lower()

    if precision in ("year", "year_only"):
        month = None
        day = None

    elif precision in ("month", "month_only"):
        day = None

    try:
        date(year, month or 1, day or 1)
    except ValueError:
        return None

    return year, month, day

def period_key(parsed, scale):

    if parsed is None:
        return None

    year, month, day = parsed

    if scale == "year":
        return f"{year:04d}"

    if month is None:
        return None

    if scale == "month":
        return f"{year:04d}-{month:02d}"

    if scale == "quarter":
        quarter = (month - 1) // 3 + 1
        return f"{year:04d}-Q{quarter}"

    raise ValueError(scale)

def stable_seed(scale, period, budget):

    digest = hashlib.sha256(
        f"42:{scale}:{period}:{budget}".encode()
    ).digest()

    return int.from_bytes(
        digest[:8], "little"
    )

def decomposition(P):

    Q = P.mean(axis=0)

    total = float(entropy(Q))
    within = float(entropy(P).mean())

    between = max(0.0, total - within)

    return {
        "population_entropy": total,
        "mean_manuscript_entropy": within,
        "between_manuscript_information": between,
        "effective_population_topics":
            float(np.exp(total)),
        "geometric_mean_manuscript_topics":
            float(np.exp(within)),
        "effective_specialization":
            float(np.exp(between)),
        "mean_effective_manuscript_topics":
            float(np.exp(entropy(P)).mean()),
    }

def matched_decomposition(
    P, budget, scale, period
):

    n = len(P)

    rng = np.random.default_rng(
        stable_seed(scale, period, budget)
    )

    values = defaultdict(list)

    for _ in range(REPLICATES):

        selected = rng.choice(
            n,
            size=budget,
            replace=False,
        )

        result = decomposition(P[selected])

        for key, value in result.items():
            values[key].append(value)

    return {
        key: describe(value)
        for key, value in values.items()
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

ids = [
    r["manuscript_id"] for r in records
]

assert ids == [
    r["manuscript_id"] for r in index
]

assert len(ids) == 1414

parsed = [
    parse_date(
        r.get("date"),
        r.get("date_precision"),
    )
    for r in index
]

groups = {}

coverage = {}

for scale in SCALES:

    group = defaultdict(list)

    for i, value in enumerate(parsed):

        key = period_key(value, scale)

        if key is not None:
            group[key].append(i)

    groups[scale] = {
        key: np.asarray(group[key], dtype=int)
        for key in sorted(group)
    }

    coverage[scale] = {
        "included_manuscripts": sum(
            len(v) for v in group.values()
        ),
        "excluded_manuscripts": (
            len(ids)
            - sum(len(v) for v in group.values())
        ),
        "periods": len(group),
        "period_counts": {
            key: len(value)
            for key, value in sorted(group.items())
        },
    }

write_json(
    OUT / "chronological-coverage.json",
    coverage,
)

summary = {
    "version": "chronological-geometry-v1",
    "manuscripts": len(ids),
    "index_sha256": sha256(
        META / "manuscript-index.json"
    ),
    "coverage": coverage,
    "budgets": list(BUDGETS),
    "replicates": REPLICATES,
    "conditions": [],
}

for weighting in WEIGHTINGS:

    for k in RESOLUTIONS:

        path = (
            SOURCE / weighting / f"k{k}"
            / "representative.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as data:

            P = data[
                "manuscript_topic_distributions"
            ].astype(np.float64)

        assert P.shape == (len(ids), k)
        assert np.all(P >= 0)
        assert np.allclose(P.sum(axis=1), 1)

        # Remove small floating-point normalization
        # errors before calculating entropy.
        P /= P.sum(axis=1, keepdims=True)

        condition = {
            "weighting": weighting,
            "k": k,
            "partition_sha256": sha256(path),
            "scales": {},
        }

        for scale in SCALES:

            directory = (
                OUT / weighting / f"k{k}" / scale
            )

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            rows = []
            distributions = []

            previous = None

            cumulative_mass = np.zeros(
                k, dtype=np.float64
            )

            cumulative_n = 0

            for period, selected in (
                groups[scale].items()
            ):

                current = P[selected]
                n = len(current)

                Q = current.mean(axis=0)

                row = {
                    "period": period,
                    "manuscripts": n,
                    **decomposition(current),
                    "js_from_previous_observed_period":
                        None,
                    "js_from_preceding_corpus":
                        None,
                    "preceding_manuscripts":
                        cumulative_n,
                    "matched": {},
                }

                if previous is not None:

                    row[
                        "js_from_previous_observed_period"
                    ] = js_divergence(
                        Q, previous
                    )

                if cumulative_n > 0:

                    historical = (
                        cumulative_mass
                        / cumulative_n
                    )

                    row[
                        "js_from_preceding_corpus"
                    ] = js_divergence(
                        Q, historical
                    )

                for budget in BUDGETS:

                    if n < budget:
                        continue

                    row["matched"][str(budget)] = (
                        matched_decomposition(
                            current,
                            budget,
                            scale,
                            period,
                        )
                    )

                rows.append(row)
                distributions.append(Q)

                previous = Q

                cumulative_mass += current.sum(
                    axis=0
                )

                cumulative_n += n

            write_json(
                directory / "periods.json",
                rows,
            )

            np.savez_compressed(
                directory / "distributions.npz",
                distributions=np.asarray(
                    distributions
                ).reshape(-1, k),
                periods=np.asarray([
                    r["period"] for r in rows
                ]),
                manuscript_counts=np.asarray([
                    r["manuscripts"] for r in rows
                ]),
            )

            condition["scales"][scale] = {
                "periods": len(rows),
                "matched_budget_coverage": {
                    str(b): sum(
                        r["manuscripts"] >= b
                        for r in rows
                    )
                    for b in BUDGETS
                },
            }

        summary["conditions"].append(condition)

        print(
            f"{weighting:22s} k={k:3d}",
            "COMPLETED",
            flush=True,
        )

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(
    OUT / "summary.json",
    summary,
)

print("\nChronological coverage:")

for scale, value in coverage.items():

    print(
        scale,
        "periods:", value["periods"],
        "included:", value["included_manuscripts"],
        "excluded:", value["excluded_manuscripts"],
    )

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
