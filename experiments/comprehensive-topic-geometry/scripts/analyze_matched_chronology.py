#!/usr/bin/env python3

import json
import time
import hashlib
import re
from pathlib import Path
from collections import defaultdict
from datetime import date

import numpy as np
from scipy.special import xlogy

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

SOURCE = RUN / "passage-clustering-v1"
META = RUN / "corrected-metadata-v1"
OUT = RUN / "matched-chronology-v1"

OUT.mkdir(parents=True, exist_ok=True)

WEIGHTINGS = (
    "passage_balanced",
    "manuscript_balanced",
)

RESOLUTIONS = (25, 50, 100, 200, 400)

PASSAGE_BUDGETS = (5, 10, 20, 50)
MANUSCRIPT_BUDGETS = (10, 20)

REPLICATES = 300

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

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

def quarter(record):

    value = record.get("date")

    if not isinstance(value, str):
        return None

    precision = str(
        record.get("date_precision") or ""
    ).lower()

    if precision in ("year", "year_only"):
        return None

    match = re.match(
        r"^(\d{4})-(\d{2})(?:-(\d{2}))?",
        value,
    )

    if not match:
        return None

    year, month, day = match.groups()

    year = int(year)
    month = int(month)
    day = int(day or 1)

    try:
        date(year, month, day)
    except ValueError:
        return None

    return f"{year:04d}-Q{(month-1)//3+1}"

def entropy(p, axis=-1):
    return -np.sum(xlogy(p, p), axis=axis)

def decomposition(P):

    Q = P.mean(axis=0)

    total = float(entropy(Q))
    within = float(entropy(P).mean())
    between = max(0.0, total - within)

    return np.asarray([
        total,
        within,
        between,
        np.exp(total),
        np.exp(within),
        np.exp(between),
    ])

METRICS = (
    "population_entropy",
    "within_entropy",
    "between_information",
    "effective_vocabulary",
    "effective_internal_diversity",
    "effective_specialization",
)

def describe(x):

    x = np.asarray(x, dtype=np.float64)

    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "median": float(np.median(x)),
        "q05": float(np.quantile(x, .05)),
        "q95": float(np.quantile(x, .95)),
    }

def summarize(values):

    values = np.asarray(values)

    return {
        name: describe(values[:, i])
        for i, name in enumerate(METRICS)
    }

def stable_seed(*parts):

    digest = hashlib.sha256(
        ":".join(map(str, parts)).encode()
    ).digest()

    return int.from_bytes(digest[:8], "little")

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

assert [
    r["manuscript_id"] for r in records
] == [
    r["manuscript_id"] for r in index
]

assert len(index) == 1414

lengths = np.asarray([
    r["source_tokens"] for r in index
])

chunks = np.asarray([
    r["chunk_count"] for r in records
])

groups = defaultdict(list)

for i, record in enumerate(index):

    period = quarter(record)

    if period is not None:
        groups[period].append(i)

groups = {
    period: np.asarray(selected, dtype=int)
    for period, selected in sorted(groups.items())
}

coverage = {}

for period, selected in groups.items():

    coverage[period] = {
        "manuscripts": len(selected),
        "source_tokens": describe(lengths[selected]),
        "passages": describe(chunks[selected]),
        "eligible": {
            str(b): {
                "count": int(
                    np.sum(chunks[selected] >= b)
                ),
                "fraction": float(
                    np.mean(chunks[selected] >= b)
                ),
            }
            for b in PASSAGE_BUDGETS
        },
    }

write_json(
    OUT / "coverage.json",
    coverage,
)

summary = {
    "version": "matched-chronology-v1",
    "index_sha256": sha256(
        META / "manuscript-index.json"
    ),
    "replicates": REPLICATES,
    "passage_budgets": list(PASSAGE_BUDGETS),
    "manuscript_budgets": list(MANUSCRIPT_BUDGETS),
    "coverage": coverage,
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

        assert counts.shape == (len(index), k)

        assert np.array_equal(
            counts.sum(axis=1),
            chunks,
        )

        P = counts / chunks[:, None]

        rows = []

        for period, selected in groups.items():

            for b in PASSAGE_BUDGETS:

                eligible = selected[
                    chunks[selected] >= b
                ]

                for m in MANUSCRIPT_BUDGETS:

                    if len(eligible) < m:
                        continue

                    rng = np.random.default_rng(
                        stable_seed(
                            42, period, b, m,
                            "manuscript-selection",
                        )
                    )

                    # Identical manuscript selections
                    # across weighting schemes and K.

                    selections = np.asarray([
                        rng.choice(
                            eligible,
                            size=m,
                            replace=False,
                        )
                        for _ in range(REPLICATES)
                    ])

                    passage_rng = np.random.default_rng(
                        stable_seed(
                            137, period, b, m,
                            weighting, k,
                        )
                    )

                    full_results = []
                    matched_results = []

                    for sample in selections:

                        full_results.append(
                            decomposition(P[sample])
                        )

                        sampled_counts = np.asarray([
                            passage_rng.multivariate_hypergeometric(
                                counts[i], b
                            )
                            for i in sample
                        ])

                        assert np.all(
                            sampled_counts.sum(axis=1) == b
                        )

                        matched_results.append(
                            decomposition(
                                sampled_counts / b
                            )
                        )

                    full_results = np.asarray(
                        full_results
                    )

                    matched_results = np.asarray(
                        matched_results
                    )

                    rows.append({
                        "period": period,
                        "passage_budget": b,
                        "manuscript_budget": m,
                        "eligible_manuscripts":
                            len(eligible),
                        "eligible_fraction": (
                            len(eligible) / len(selected)
                        ),
                        "eligible_source_tokens":
                            describe(lengths[eligible]),
                        "eligible_full_population":
                            dict(zip(
                                METRICS,
                                decomposition(P[eligible])
                                .tolist(),
                            )),
                        "matched_manuscripts_only":
                            summarize(full_results),
                        "doubly_matched":
                            summarize(matched_results),
                        "paired_sampling_difference":
                            summarize(
                                matched_results
                                - full_results
                            ),
                    })

        directory = OUT / weighting / f"k{k}"

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        write_json(
            directory / "periods.json",
            rows,
        )

        summary["conditions"].append({
            "weighting": weighting,
            "k": k,
            "partition_sha256": sha256(path),
            "rows": rows,
        })

        print(
            f"{weighting:22s} k={k:3d}",
            f"comparisons={len(rows)}",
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

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
