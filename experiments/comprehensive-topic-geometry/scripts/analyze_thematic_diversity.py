#!/usr/bin/env python3

import json
import hashlib
import time
from pathlib import Path
from itertools import combinations

import numpy as np

from scipy.special import gammaln
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

SOURCE = RUN / "passage-clustering-v1"
GEOMETRY = RUN / "corrected-geometry-v1"
META = RUN / "corrected-metadata-v1"
OUT = RUN / "thematic-diversity-v1"

OUT.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = (25, 50, 100, 200, 400)
BUDGETS = (5, 10, 20, 50, 100)
SEEDS = (42, 137, 271, 577, 997)
REPLICATES = 200

WEIGHTINGS = (
    "passage_balanced",
    "manuscript_balanced",
)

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

def describe(x):
    x = np.asarray(x, dtype=np.float64)

    if not len(x):
        return None

    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "median": float(np.median(x)),
        "q05": float(np.quantile(x, .05)),
        "q95": float(np.quantile(x, .95)),
        "min": float(x.min()),
        "max": float(x.max()),
    }

def correlation(x, y):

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

    result = spearmanr(x, y)

    return {
        "n": int(len(x)),
        "rho": float(result.statistic),
        "unadjusted_pvalue": float(result.pvalue),
    }

def log_choose(n, k):
    return (
        gammaln(n + 1)
        - gammaln(k + 1)
        - gammaln(n - k + 1)
    )

def expected_richness(counts, budget):

    counts = counts[counts > 0]
    n = int(counts.sum())

    assert budget <= n

    remaining = n - counts

    absent = np.zeros(
        len(counts),
        dtype=np.float64
    )

    valid = remaining >= budget

    absent[valid] = np.exp(
        log_choose(remaining[valid], budget)
        - log_choose(n, budget)
    )

    absent = np.clip(absent, 0, 1)

    return float(np.sum(1 - absent))

def matched_entropy(counts, budget, rng):

    counts = counts[counts > 0]
    n = int(counts.sum())

    if n == budget:

        p = counts / n
        h = -np.sum(p * np.log(p))

        return {
            "mean_entropy": float(h),
            "mean_effective_topics": float(np.exp(h)),
            "std_effective_topics": 0.0,
        }

    samples = rng.multivariate_hypergeometric(
        counts,
        budget,
        size=REPLICATES,
    )

    p = samples / budget

    entropy = -np.sum(
        p * np.log(np.maximum(p, 1e-30)),
        axis=1
    )

    effective = np.exp(entropy)

    return {
        "mean_entropy": float(entropy.mean()),
        "mean_effective_topics": float(effective.mean()),
        "std_effective_topics": float(effective.std()),
    }

def seed_for(mid, budget):

    digest = hashlib.sha256(
        f"42:{mid}:{budget}".encode()
    ).digest()

    return int.from_bytes(digest[:8], "little")

manifest = read_json(
    META / "migration-manifest.json"
)

source_summary = read_json(
    SOURCE / "summary.json"
)

assert source_summary["matrix_sha256"] == (
    manifest["original_matrix_sha256"]
)

assert source_summary["index_sha256"] == (
    manifest["corrected_index_sha256"]
)

assert sha256(
    META / "manuscript-index.json"
) == manifest["corrected_index_sha256"]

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

internal = read_json(
    GEOMETRY / "internal-geometry.json"
)

geometry = {
    r["manuscript_id"]: r
    for r in internal
}

n = len(records)

assert n == 1414

counts = np.asarray([
    r["chunk_count"] for r in records
])

tokens = np.asarray([
    r["source_tokens"] for r in index
])

dispersion = np.asarray([
    geometry[r["manuscript_id"]]["semantic_dispersion"]
    for r in records
])

summary = {
    "version": "thematic-diversity-v1",
    "matrix_sha256": manifest["original_matrix_sha256"],
    "index_sha256": manifest["corrected_index_sha256"],
    "source_summary_sha256": sha256(
        SOURCE / "summary.json"
    ),
    "manuscripts": n,
    "passages": int(counts.sum()),
    "budgets": list(BUDGETS),
    "replicates": REPLICATES,
    "conditions": [],
    "weighting_comparisons": [],
}

started = time.monotonic()

for k in RESOLUTIONS:

    partitions = {}

    for weighting in WEIGHTINGS:

        directory = SOURCE / weighting / f"k{k}"

        partitions[weighting] = []

        for seed in SEEDS:

            with np.load(
                directory / f"seed-{seed}.npz",
                allow_pickle=False
            ) as data:

                partitions[weighting].append(
                    data["labels"].copy()
                )

        out = OUT / weighting / f"k{k}"
        out.mkdir(parents=True, exist_ok=True)

        representative_path = (
            directory / "representative.npz"
        )

        with np.load(
            representative_path,
            allow_pickle=False
        ) as data:

            table = data["manuscript_topic_counts"]
            P = data["manuscript_topic_distributions"]

        assert table.shape == (n, k)
        assert np.array_equal(table.sum(axis=1), counts)
        assert np.allclose(P, table / counts[:, None])

        entropy = -np.sum(
            P * np.log(np.maximum(P, 1e-30)),
            axis=1
        )

        effective = np.exp(entropy)

        richness = np.count_nonzero(
            table, axis=1
        )

        rows = []

        for i, record in enumerate(records):

            mid = record["manuscript_id"]

            row = {
                "manuscript_id": mid,
                "title": record["title"],
                "date": record.get("date"),
                "chunks": int(counts[i]),
                "source_tokens": int(tokens[i]),
                "semantic_dispersion": float(
                    dispersion[i]
                ),
                "topic_richness": int(richness[i]),
                "topic_entropy": float(entropy[i]),
                "effective_topics": float(effective[i]),
                "dominant_topic": int(P[i].argmax()),
                "dominant_topic_fraction": float(
                    P[i].max()
                ),
                "matched": {},
            }

            for budget in BUDGETS:

                if counts[i] < budget:
                    continue

                rng = np.random.default_rng(
                    seed_for(mid, budget)
                )

                row["matched"][str(budget)] = {
                    "expected_richness":
                        expected_richness(
                            table[i], budget
                        ),
                    **matched_entropy(
                        table[i], budget, rng
                    ),
                }

            rows.append(row)

        write_json(
            out / "manuscript-diversity.json",
            rows
        )

        matched_summary = {}

        for budget in BUDGETS:

            eligible = [
                r for r in rows
                if str(budget) in r["matched"]
            ]

            if not eligible:
                continue

            matched = np.asarray([
                r["matched"][str(budget)][
                    "mean_effective_topics"
                ]
                for r in eligible
            ])

            expected = np.asarray([
                r["matched"][str(budget)][
                    "expected_richness"
                ]
                for r in eligible
            ])

            lengths = [
                r["source_tokens"]
                for r in eligible
            ]

            full = [
                r["effective_topics"]
                for r in eligible
            ]

            D = [
                r["semantic_dispersion"]
                for r in eligible
            ]

            matched_summary[str(budget)] = {
                "eligible_manuscripts": len(eligible),
                "expected_richness": describe(expected),
                "matched_effective_topics":
                    describe(matched),
                "full_effective_topics":
                    describe(full),
                "length_vs_full":
                    correlation(lengths, full),
                "length_vs_matched":
                    correlation(lengths, matched),
                "dispersion_vs_matched":
                    correlation(D, matched),
                "full_vs_matched":
                    correlation(full, matched),
            }

        topics = []

        for c in range(k):

            mass = P[:, c]
            total = float(mass.sum())

            if total > 0:

                q = mass / total

                # Inverse concentration of topic mass
                # across manuscripts.

                effective_manuscripts = float(
                    1 / np.sum(q ** 2)
                )

            else:
                effective_manuscripts = 0.0

            topics.append({
                "topic": c,
                "passages": int(table[:, c].sum()),
                "distinct_manuscripts": int(
                    np.count_nonzero(table[:, c])
                ),
                "manuscript_balanced_mass": total,
                "effective_manuscript_count":
                    effective_manuscripts,
                "largest_manuscript_share": (
                    float(mass.max() / total)
                    if total > 0 else None
                ),
                "manuscripts_with_10pct_or_more": int(
                    np.count_nonzero(mass >= .1)
                ),
                "manuscripts_with_50pct_or_more": int(
                    np.count_nonzero(mass >= .5)
                ),
            })

        write_json(
            out / "topic-recurrence.json",
            topics
        )

        entry = {
            "weighting": weighting,
            "k": k,
            "topic_richness": describe(richness),
            "effective_topics": describe(effective),
            "dominant_topic_fraction":
                describe(P.max(axis=1)),
            "length_vs_effective_topics":
                correlation(tokens, effective),
            "dispersion_vs_effective_topics":
                correlation(dispersion, effective),
            "effective_manuscripts_per_topic":
                describe([
                    t["effective_manuscript_count"]
                    for t in topics
                ]),
            "matched": matched_summary,
        }

        summary["conditions"].append(entry)

        write_json(
            out / "summary.json",
            entry
        )

        print(
            f"{weighting:22s}",
            f"k={k:3d}",
            f"mean topics={effective.mean():.3f}",
            f"median topics={np.median(effective):.3f}",
            flush=True
        )

    # Compare all 25 cross-weighting pairs against
    # the 10 within-weighting pairs in each condition.

    A = partitions["passage_balanced"]
    B = partitions["manuscript_balanced"]

    within_A = [
        adjusted_rand_score(a, b)
        for a, b in combinations(A, 2)
    ]

    within_B = [
        adjusted_rand_score(a, b)
        for a, b in combinations(B, 2)
    ]

    cross = [
        adjusted_rand_score(a, b)
        for a in A
        for b in B
    ]

    baseline = (
        np.mean(within_A)
        + np.mean(within_B)
    ) / 2

    summary["weighting_comparisons"].append({
        "k": k,
        "within_passage_balanced":
            describe(within_A),
        "within_manuscript_balanced":
            describe(within_B),
        "cross_weighting":
            describe(cross),
        "within_minus_cross_ari": float(
            baseline - np.mean(cross)
        ),
    })

summary["elapsed_seconds"] = (
    time.monotonic() - started
)

summary["new_embeddings_generated"] = 0

write_json(
    OUT / "summary.json",
    summary
)

print("\nWeighting comparisons:")

for r in summary["weighting_comparisons"]:

    print(
        f'k={r["k"]:3d}',
        f'passage={r["within_passage_balanced"]["mean"]:.4f}',
        f'manuscript={r["within_manuscript_balanced"]["mean"]:.4f}',
        f'cross={r["cross_weighting"]["mean"]:.4f}',
        f'gap={r["within_minus_cross_ari"]:.4f}'
    )

print("\nElapsed seconds:", summary["elapsed_seconds"])
print("Results:", OUT)
