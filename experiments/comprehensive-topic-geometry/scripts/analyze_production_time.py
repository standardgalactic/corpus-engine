#!/usr/bin/env python3

import json
import hashlib
import time
from pathlib import Path

import numpy as np

from scipy.special import xlogy
from scipy.stats import hypergeom

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

SOURCE = RUN / "passage-clustering-v1"
META = RUN / "corrected-metadata-v1"
OUT = RUN / "production-time-v1"

OUT.mkdir(parents=True, exist_ok=True)

WEIGHTINGS = (
    "passage_balanced",
    "manuscript_balanced",
)

RESOLUTIONS = (25, 50, 100, 200, 400)

WINDOWS = (25, 50, 100)
STRIDE = 5
PASSAGE_BUDGET = 20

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

    return float(max(
        0.0,
        entropy(midpoint)
        - (entropy(p) + entropy(q)) / 2,
    ))

def expected_sample_entropy(counts, budget):

    counts = counts[counts > 0]

    n = int(counts.sum())

    assert n >= budget

    x = np.arange(1, budget + 1)

    p = x / budget

    contribution = -p * np.log(p)

    probabilities = hypergeom.pmf(
        x[None, :],
        n,
        counts[:, None],
        budget,
    )

    return float(
        np.sum(
            probabilities
            * contribution[None, :]
        )
    )

def valid_day(record):

    value = record.get("date")

    if not isinstance(value, str):
        return None

    precision = str(
        record.get("date_precision") or ""
    ).lower()

    if precision in (
        "year", "year_only",
        "month", "month_only",
    ):
        return None

    try:
        return np.datetime64(value[:10], "D")
    except ValueError:
        return None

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

chunks = np.asarray([
    r["chunk_count"] for r in records
])

lengths = np.asarray([
    r["source_tokens"] for r in index
])

dates = [
    valid_day(r) for r in index
]

ordered = np.asarray(
    sorted(
        [
            i for i, d in enumerate(dates)
            if d is not None
            and not np.isnat(d)
        ],
        key=lambda i: (
            dates[i],
            ids[i],
        ),
    ),
    dtype=int,
)

eligible = ordered[
    chunks[ordered] >= PASSAGE_BUDGET
]

populations = {
    "all_day_dated": ordered,
    "eligible_20": eligible,
}

summary = {
    "version": "production-time-v1",
    "index_sha256": sha256(
        META / "manuscript-index.json"
    ),
    "windows": list(WINDOWS),
    "stride": STRIDE,
    "passage_budget": PASSAGE_BUDGET,
    "population_sizes": {
        key: len(value)
        for key, value in populations.items()
    },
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

            counts = data[
                "manuscript_topic_counts"
            ].astype(np.int64)

        assert counts.shape == (len(ids), k)

        assert np.array_equal(
            counts.sum(axis=1),
            chunks,
        )

        P = counts / chunks[:, None]
        H = entropy(P)

        rarefied = np.full(
            len(ids),
            np.nan,
        )

        for i in eligible:

            rarefied[i] = (
                expected_sample_entropy(
                    counts[i],
                    PASSAGE_BUDGET,
                )
            )

        condition = {
            "weighting": weighting,
            "k": k,
            "partition_sha256": sha256(path),
            "populations": {},
        }

        for population, sequence in (
            populations.items()
        ):

            condition["populations"][
                population
            ] = {}

            for width in WINDOWS:

                directory = (
                    OUT / weighting / f"k{k}"
                    / population / f"w{width}"
                )

                directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                rows = []
                distributions = []

                for end in range(
                    width,
                    len(sequence) + 1,
                    STRIDE,
                ):

                    selected = sequence[
                        end-width:end
                    ]

                    Q = P[selected].mean(axis=0)

                    total = float(entropy(Q))
                    within = float(H[selected].mean())

                    between = max(
                        0.0,
                        total - within,
                    )

                    first = dates[selected[0]]
                    last = dates[selected[-1]]

                    duration = int(
                        (last - first)
                        / np.timedelta64(1, "D")
                    ) + 1

                    matched = rarefied[selected]
                    valid = np.isfinite(matched)

                    row = {
                        "start_position": end-width,
                        "end_position": end,
                        "start_date": str(first),
                        "end_date": str(last),
                        "duration_days": duration,
                        "manuscripts": width,
                        "median_tokens": float(
                            np.median(lengths[selected])
                        ),
                        "mean_tokens": float(
                            lengths[selected].mean()
                        ),
                        "population_entropy": total,
                        "within_entropy": within,
                        "between_information": between,
                        "effective_vocabulary":
                            float(np.exp(total)),
                        "effective_internal_diversity":
                            float(np.exp(within)),
                        "effective_specialization":
                            float(np.exp(between)),
                        "eligible_fraction":
                            float(valid.mean()),
                        "rarefied_within_entropy":
                            float(matched[valid].mean())
                            if valid.any() else None,
                        "js_from_previous_disjoint_window":
                            None,
                        "js_from_preceding_corpus":
                            None,
                    }

                    if end >= 2 * width:

                        previous = sequence[
                            end-2*width:end-width
                        ]

                        previous_Q = (
                            P[previous].mean(axis=0)
                        )

                        row[
                            "js_from_previous_disjoint_window"
                        ] = js_divergence(
                            Q,
                            previous_Q,
                        )

                    if end > width:

                        historical = sequence[
                            :end-width
                        ]

                        historical_Q = (
                            P[historical].mean(axis=0)
                        )

                        row[
                            "js_from_preceding_corpus"
                        ] = js_divergence(
                            Q,
                            historical_Q,
                        )

                    rows.append(row)
                    distributions.append(Q)

                write_json(
                    directory / "windows.json",
                    rows,
                )

                np.savez_compressed(
                    directory / "distributions.npz",
                    distributions=np.asarray(
                        distributions
                    ).reshape(-1, k),
                    end_positions=np.asarray([
                        r["end_position"]
                        for r in rows
                    ]),
                )

                condition["populations"][
                    population
                ][str(width)] = {
                    "windows": len(rows),
                }

        summary["conditions"].append(
            condition
        )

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

print("\nPopulation sizes:")

for key, value in (
    summary["population_sizes"].items()
):
    print(key, value)

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
