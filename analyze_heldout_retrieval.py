"""Discriminative retrieval against disjoint manuscript references."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from corpus_configuration import inventory_directory


VERSION = "heldout-retrieval-v1"

ROOT = inventory_directory()

RUN = (
    ROOT / "representations"
    / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0"
)

PREVIOUS = (
    ROOT / "comparative-analysis"
    / "fixed-reference-scaling-v1"
)

OUTPUT = ROOT / "comparative-analysis" / VERSION
OUTPUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 137, 271, 577, 997)
LENGTHS = (1, 2, 4, 8, 16)

POLICIES = (
    "random",
    "contiguous",
    "distributed",
    "boundary",
    "centrality",
    "diversity",
    "coverage",
)

GEOMETRIES = (
    "original",
    "corpus_centred",
)

METRICS = (
    "source_cosine",
    "competitor_cosine",
    "margin",
    "rank",
    "reciprocal_rank",
    "top1",
    "top5",
    "top10",
    "hard_negative_accuracy",
    "hard_negative_margin",
    "neighbour_overlap_10",
    "neighbour_overlap_20",
)

BOOTSTRAPS = 10000


def read_json(path):
    return json.loads(path.read_text())


def write_json(name, value):
    path = OUTPUT / name
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize(x):
    x = np.asarray(x, dtype=np.float64)

    norms = np.linalg.norm(
        x, axis=-1, keepdims=True
    )

    if (
        not np.isfinite(norms).all()
        or np.any(norms <= 1e-12)
    ):
        raise ValueError("Invalid vector norm")

    return x / norms


def describe(values):
    x = np.asarray(values, dtype=np.float64)

    assert len(x) > 0
    assert np.isfinite(x).all()

    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "sd": (
            float(x.std(ddof=1))
            if len(x) > 1 else None
        ),
        "minimum": float(x.min()),
        "p05": float(np.percentile(x, 5)),
        "p95": float(np.percentile(x, 95)),
        "maximum": float(x.max()),
    }


def paired_effect(a, b):
    delta = (
        np.asarray(a, dtype=np.float64)
        - np.asarray(b, dtype=np.float64)
    )

    rng = np.random.default_rng(42)

    samples = rng.integers(
        0, len(delta),
        size=(BOOTSTRAPS, len(delta)),
    )

    means = delta[samples].mean(axis=1)

    return {
        **describe(delta),
        "bootstrap_mean_ci95": [
            float(v) for v in
            np.percentile(means, [2.5, 97.5])
        ],
        "positive_fraction": float(
            np.mean(delta > 0)
        ),
        "negative_fraction": float(
            np.mean(delta < 0)
        ),
        "tie_fraction": float(
            np.mean(delta == 0)
        ),
    }


def overlaps(a, b):
    return (
        a["section"] == b["section"]
        and a["token_start"] < b["token_end"]
        and b["token_start"] < a["token_end"]
    )


def unique_tokens(chunks):
    intervals = defaultdict(list)

    for chunk in chunks:
        intervals[chunk["section"]].append((
            chunk["token_start"],
            chunk["token_end"],
        ))

    total = 0

    for values in intervals.values():
        values.sort()
        start, end = values[0]

        for a, b in values[1:]:
            if a <= end:
                end = max(end, b)
            else:
                total += end - start
                start, end = a, b

        total += end - start

    return total


# Load and validate provenance.

manifest = read_json(
    RUN / "run-manifest.json"
)

previous_summary = read_json(
    PREVIOUS / "analysis-summary.json"
)

population_path = ROOT / "selected-manuscripts.json"
population_hash = file_hash(population_path)

assert (
    manifest["population_sha256"]
    == previous_summary["population_sha256"]
    == population_hash
)

assert (
    manifest["run_identity"]
    == previous_summary["reference_run_identity"]
)

index_path = RUN / "full/document-index.json"
index = read_json(index_path)

population = {
    r["document_id"]: r
    for r in read_json(population_path)
}

assert len(population) == 456

partition_path = (
    PREVIOUS / "reference-partitions.json"
)

partitions = read_json(partition_path)

partition_lookup = {}

for record in partitions:
    key = (
        record["document_id"],
        record["seed"],
    )

    assert key not in partition_lookup
    partition_lookup[key] = record

document_ids = sorted({
    r["document_id"]
    for r in partitions
})

assert len(document_ids) == 201
assert len(partitions) == 1005

assert set(partition_lookup) == {
    (doc, seed)
    for doc in document_ids
    for seed in SEEDS
}

assert len({
    population[doc]["leakage_group_id"]
    for doc in document_ids
}) == len(document_ids)

records = {
    r["document_id"]: r
    for r in index
}

vectors = {}
chunks = {}

for doc in document_ids:
    record = records[doc]

    assert (
        record["run_identity"]
        == manifest["run_identity"]
    )

    assert (
        record["leakage_group_id"]
        == population[doc]["leakage_group_id"]
    )

    path = (
        RUN / "completed"
        / record["vectors_file"]
    )

    assert (
        file_hash(path)
        == record["vectors_sha256"]
    )

    with np.load(path, allow_pickle=False) as data:
        x = data["chunks"].astype(np.float64)

    chunks[doc] = record["chunks"]

    assert x.shape == (
        len(chunks[doc]), 768
    )

    assert np.isfinite(x).all()

    assert np.allclose(
        np.linalg.norm(x, axis=1),
        1.0,
        atol=1e-5,
    )

    vectors[doc] = x


# Validate all partitions and selection orders.

for (doc, seed), partition in partition_lookup.items():
    candidate = partition["candidate_indices"]
    reference = partition["reference_indices"]

    assert len(candidate) >= max(LENGTHS)
    assert len(reference) >= 3

    assert len(candidate) == len(set(candidate))
    assert len(reference) == len(set(reference))

    assert all(
        0 <= i < len(chunks[doc])
        for i in candidate + reference
    )

    assert not (
        set(candidate) & set(reference)
    )

    assert not any(
        overlaps(
            chunks[doc][i],
            chunks[doc][j],
        )
        for i in candidate
        for j in reference
    )

    assert set(
        partition["selection_orders"]
    ) == set(POLICIES)

    for policy, order in (
        partition["selection_orders"].items()
    ):
        assert len(order) == max(LENGTHS)
        assert len(set(order)) == len(order)
        assert set(order) <= set(candidate)


# Construct retrieval matrices.
#
# Corpus centring is applied after pooling.
# The same held-out reference mean is subtracted
# from every query and reference within a replicate.

rows = []
background_norms = []
reference_diagnostics = []

print("\nSTRICTLY HELD-OUT RETRIEVAL")
print("=" * 78)

with threadpool_limits(limits=2):

    for seed in SEEDS:
        references = []

        for doc in document_ids:
            partition = partition_lookup[
                doc, seed
            ]

            indices = partition[
                "reference_indices"
            ]

            references.append(
                normalize(
                    vectors[doc][indices].mean(axis=0)
                )
            )

        references = np.stack(references)

        background = references.mean(axis=0)

        background_norms.append({
            "seed": seed,
            "norm": float(
                np.linalg.norm(background)
            ),
        })

        reference_geometries = {
            "original": references,
            "corpus_centred": normalize(
                references - background
            ),
        }

        for geometry, reference_matrix in (
            reference_geometries.items()
        ):
            reference_similarity = np.clip(
                reference_matrix
                @ reference_matrix.T,
                -1.0, 1.0,
            )

            np.fill_diagonal(
                reference_similarity,
                -np.inf,
            )

            reference_order = np.argsort(
                -reference_similarity,
                axis=1,
                kind="stable",
            )

            reference_diagnostics.append({
                "seed": seed,
                "geometry": geometry,
                "mean_nearest_reference_cosine": float(
                    np.max(
                        reference_similarity,
                        axis=1,
                    ).mean()
                ),
            })

            for policy in POLICIES:
                for length in LENGTHS:

                    query_vectors = []
                    token_counts = []

                    for doc in document_ids:
                        partition = partition_lookup[
                            doc, seed
                        ]

                        selected = partition[
                            "selection_orders"
                        ][policy][:length]

                        query_vectors.append(
                            normalize(
                                vectors[doc][selected].mean(
                                    axis=0
                                )
                            )
                        )

                        token_counts.append(
                            unique_tokens([
                                chunks[doc][i]
                                for i in selected
                            ])
                        )

                    queries = np.stack(
                        query_vectors
                    )

                    if geometry == "corpus_centred":
                        queries = normalize(
                            queries - background
                        )

                    scores = np.clip(
                        queries @ reference_matrix.T,
                        -1.0, 1.0,
                    )

                    for i, doc in enumerate(document_ids):
                        source = float(scores[i, i])

                        competing = scores[i].copy()
                        competing[i] = -np.inf

                        competitor = int(
                            np.argmax(competing)
                        )

                        competitor_score = float(
                            competing[competitor]
                        )

                        rank = 1 + int(
                            np.sum(
                                competing >= source
                            )
                        )

                        hard_indices = (
                            reference_order[i, :10]
                        )

                        hard_scores = scores[
                            i, hard_indices
                        ]

                        query_order = np.argsort(
                            -competing,
                            kind="stable",
                        )

                        row = {
                            "document_id": doc,
                            "title": population[doc]["title"],
                            "seed": seed,
                            "geometry": geometry,
                            "policy": policy,
                            "chunks": length,
                            "retained_tokens": token_counts[i],
                            "source_cosine": source,
                            "competitor_cosine": competitor_score,
                            "competitor_document_id": (
                                document_ids[competitor]
                            ),
                            "margin": (
                                source - competitor_score
                            ),
                            "rank": rank,
                            "reciprocal_rank": 1.0 / rank,
                            "top1": int(rank == 1),
                            "top5": int(rank <= 5),
                            "top10": int(rank <= 10),
                            "hard_negative_accuracy": float(
                                np.mean(
                                    source > hard_scores
                                )
                            ),
                            "hard_negative_margin": (
                                source
                                - float(hard_scores.max())
                            ),
                        }

                        for k in (10, 20):
                            row[
                                f"neighbour_overlap_{k}"
                            ] = len(
                                set(query_order[:k])
                                & set(reference_order[i, :k])
                            ) / k

                        rows.append(row)

        print(
            f"seed={seed} | "
            f"evaluations={len(rows)}",
            flush=True,
        )


assert len(rows) == 70350

with (
    OUTPUT / "retrieval-results.csv"
).open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


# Average replicates within manuscripts.

grouped = defaultdict(list)

for row in rows:
    grouped[
        row["geometry"],
        row["policy"],
        row["chunks"],
        row["document_id"],
    ].append(row)

document_results = {}

for key, values in grouped.items():
    assert len(values) == len(SEEDS)

    assert {
        r["seed"] for r in values
    } == set(SEEDS)

    document_results[key] = {
        metric: float(np.mean([
            r[metric] for r in values
        ]))
        for metric in (
            *METRICS,
            "retained_tokens",
        )
    }


def values(geometry, policy, length, metric):
    return np.array([
        document_results[
            geometry, policy, length, doc
        ][metric]
        for doc in document_ids
    ])


write_json(
    "document-results.json",
    [
        {
            "geometry": geometry,
            "policy": policy,
            "chunks": length,
            "document_id": doc,
            **result,
        }
        for (
            geometry, policy, length, doc
        ), result in document_results.items()
    ],
)


# Verify original held-out cosine scores against
# the preceding fixed-reference experiment.

previous_scaling = read_json(
    PREVIOUS / "scaling-summary.json"
)

for policy in POLICIES:
    for length in LENGTHS:
        expected = previous_scaling[
            policy
        ][str(length)][
            "heldout_agreement"
        ]["mean"]

        observed = values(
            "original",
            policy,
            length,
            "source_cosine",
        ).mean()

        assert np.isclose(
            expected,
            observed,
            atol=1e-8,
            rtol=0,
        ), (
            policy, length,
            expected, observed,
        )


# Main retrieval profiles.

summary = {}

for geometry in GEOMETRIES:
    summary[geometry] = {}

    for policy in POLICIES:
        summary[geometry][policy] = {}

        for length in LENGTHS:
            summary[geometry][policy][
                str(length)
            ] = {
                metric: describe(
                    values(
                        geometry,
                        policy,
                        length,
                        metric,
                    )
                )
                for metric in (
                    *METRICS,
                    "retained_tokens",
                )
            }

write_json(
    "retrieval-summary.json",
    summary,
)


def print_table(metric, title, percentage=False):
    print(f"\n{title}")
    print("=" * 78)

    for geometry in GEOMETRIES:
        print(f"\n{geometry.upper()}")

        print(
            f"{'Policy':<16}"
            + "".join(
                f"{str(k)+' chunks':>12}"
                for k in LENGTHS
            )
        )

        for policy in POLICIES:
            numbers = [
                summary[geometry][policy][str(k)][
                    metric
                ]["mean"]
                for k in LENGTHS
            ]

            formatted = (
                "".join(
                    f"{v:>12.2%}" for v in numbers
                )
                if percentage
                else "".join(
                    f"{v:>12.6f}" for v in numbers
                )
            )

            print(
                f"{policy:<16}" + formatted
            )


print_table(
    "top1",
    "HELD-OUT TOP-1 RETRIEVAL",
    percentage=True,
)

print_table(
    "top5",
    "HELD-OUT TOP-5 RETRIEVAL",
    percentage=True,
)

print_table(
    "reciprocal_rank",
    "MEAN RECIPROCAL RANK",
)

print_table(
    "margin",
    "DISCRIMINATIVE MARGIN",
)

print_table(
    "hard_negative_accuracy",
    "HARD-NEGATIVE ACCURACY",
    percentage=True,
)


# Paired comparisons against random selection.

random_effects = {}

print("\nTOP-1 ADVANTAGE OVER RANDOM")
print("=" * 78)

for geometry in GEOMETRIES:
    print(f"\n{geometry.upper()}")

    random_effects[geometry] = {}

    for policy in POLICIES:
        if policy == "random":
            continue

        effects = {}

        for length in LENGTHS:
            effects[str(length)] = {
                metric: paired_effect(
                    values(
                        geometry,
                        policy,
                        length,
                        metric,
                    ),
                    values(
                        geometry,
                        "random",
                        length,
                        metric,
                    ),
                )
                for metric in (
                    "top1",
                    "top5",
                    "reciprocal_rank",
                    "margin",
                    "source_cosine",
                    "retained_tokens",
                )
            }

        random_effects[geometry][policy] = effects

        print(
            f"{policy:<16}"
            + "".join(
                f"{effects[str(k)]['top1']['mean']:>+12.2%}"
                for k in LENGTHS
            )
        )

write_json(
    "random-baseline-effects.json",
    random_effects,
)


# Cross-budget comparisons.

cross_budget = {}

print("\nCROSS-BUDGET TOP-1 COMPARISONS")
print("=" * 78)

for geometry in GEOMETRIES:
    print(f"\n{geometry.upper()}")

    cross_budget[geometry] = {}

    for policy in POLICIES:
        if policy == "random":
            continue

        cross_budget[geometry][policy] = {}

        for short, long in zip(
            LENGTHS[:-1], LENGTHS[1:]
        ):
            result = {
                metric: paired_effect(
                    values(
                        geometry,
                        policy,
                        short,
                        metric,
                    ),
                    values(
                        geometry,
                        "random",
                        long,
                        metric,
                    ),
                )
                for metric in (
                    "top1",
                    "reciprocal_rank",
                    "margin",
                    "source_cosine",
                    "retained_tokens",
                )
            }

            cross_budget[geometry][policy][
                f"{short}-vs-{long}"
            ] = result

            effect = result["top1"]

            print(
                f"{policy:<14} "
                f"{short:>2} vs random {long:>2} "
                f"delta={effect['mean']:+.2%} "
                f"positive={effect['positive_fraction']:.2%}"
            )

write_json(
    "cross-budget-effects.json",
    cross_budget,
)


# Equivalent random-selection budgets.
#
# Fit a nondecreasing random performance curve
# using isotonic regression.
#
# Interpolate in log2 budget coordinates.
# Do not extrapolate beyond observed budgets.

def equivalent_budget(target, budgets, performance):
    budgets = np.asarray(
        budgets, dtype=np.float64
    )

    performance = np.asarray(
        performance, dtype=np.float64
    )

    log_budget = np.log2(budgets)

    fitted = IsotonicRegression(
        increasing=True
    ).fit_transform(
        log_budget,
        performance,
    )

    if target < fitted[0] - 1e-12:
        return {
            "status": "below_observed_range",
            "equivalent_budget": None,
            "fitted_curve": fitted.tolist(),
        }

    if target > fitted[-1] + 1e-12:
        return {
            "status": "above_observed_range",
            "equivalent_budget": None,
            "fitted_curve": fitted.tolist(),
        }

    # Use the smallest budget reaching the target.
    for i, value in enumerate(fitted):
        if value >= target - 1e-12:
            if i == 0:
                equivalent = budgets[0]
            elif value <= fitted[i - 1] + 1e-12:
                equivalent = budgets[i - 1]
            else:
                fraction = np.clip(
                    (target - fitted[i - 1])
                    / (value - fitted[i - 1]),
                    0.0, 1.0,
                )

                equivalent = 2 ** (
                    log_budget[i - 1]
                    + fraction * (
                        log_budget[i]
                        - log_budget[i - 1]
                    )
                )

            return {
                "status": "interpolated",
                "equivalent_budget": float(equivalent),
                "fitted_curve": fitted.tolist(),
            }

    raise RuntimeError("Interpolation failed")


efficiency = []

print("\nEQUIVALENT RANDOM-SELECTION BUDGETS")
print("=" * 78)

for geometry in GEOMETRIES:
    print(f"\n{geometry.upper()}")

    for policy in POLICIES:
        if policy == "random":
            continue

        for length in LENGTHS:

            for metric in (
                "top1",
                "reciprocal_rank",
                "source_cosine",
            ):
                random_curve = [
                    values(
                        geometry,
                        "random",
                        k,
                        metric,
                    ).mean()
                    for k in LENGTHS
                ]

                target = float(
                    values(
                        geometry,
                        policy,
                        length,
                        metric,
                    ).mean()
                )

                result = equivalent_budget(
                    target,
                    LENGTHS,
                    random_curve,
                )

                equivalent = result[
                    "equivalent_budget"
                ]

                ratio = (
                    equivalent / length
                    if equivalent is not None
                    else None
                )

                efficiency.append({
                    "geometry": geometry,
                    "policy": policy,
                    "chunks": length,
                    "metric": metric,
                    "target_performance": target,
                    "random_performance": random_curve,
                    "efficiency_ratio": ratio,
                    **result,
                })

                if metric == "top1":
                    if equivalent is None:
                        label = result["status"]
                    else:
                        label = (
                            f"{equivalent:.3f} chunks "
                            f"ratio={ratio:.3f}"
                        )

                    print(
                        f"{policy:<14} "
                        f"k={length:<2} "
                        f"{label}"
                    )

write_json(
    "equivalent-random-budgets.json",
    efficiency,
)


# Effects of changing the evaluation geometry
# while preserving identical selected material.

centring = {}

print("\nTOP-1 EFFECT OF CORPUS CENTRING")
print("=" * 78)

for policy in POLICIES:
    centring[policy] = {}

    for length in LENGTHS:
        centring[policy][str(length)] = {
            metric: paired_effect(
                values(
                    "corpus_centred",
                    policy,
                    length,
                    metric,
                ),
                values(
                    "original",
                    policy,
                    length,
                    metric,
                ),
            )
            for metric in METRICS
        }

    print(
        f"{policy:<16}"
        + "".join(
            f"{centring[policy][str(k)]['top1']['mean']:>+12.2%}"
            for k in LENGTHS
        )
    )

write_json(
    "centring-effects.json",
    centring,
)


# Preserve confusion relationships.

confusions = defaultdict(list)

for row in rows:
    if row["top1"]:
        continue

    key = (
        row["geometry"],
        row["policy"],
        row["chunks"],
        row["document_id"],
        row["competitor_document_id"],
    )

    confusions[key].append(row)

edges = []

for (
    geometry, policy, length, source, target
), observations in confusions.items():

    edges.append({
        "geometry": geometry,
        "policy": policy,
        "chunks": length,
        "source_document_id": source,
        "source_title": population[source]["title"],
        "competitor_document_id": target,
        "competitor_title": population[target]["title"],
        "observations": len(observations),
        "mean_margin": float(np.mean([
            r["margin"] for r in observations
        ])),
    })

edges.sort(
    key=lambda r: (
        -r["observations"],
        r["mean_margin"],
    )
)

write_json(
    "confusion-network.json",
    edges,
)


# Distinguish resemblance from identification
# using the same threshold as the earlier experiment.

resemblance_failures = {}

print("\nHIGH-RESEMBLANCE RETRIEVAL FAILURES")
print("=" * 78)

for policy in POLICIES:
    resemblance_failures[policy] = {}

    for length in LENGTHS:
        subset = [
            r for r in rows
            if r["geometry"] == "original"
            and r["policy"] == policy
            and r["chunks"] == length
            and r["source_cosine"] >= 0.95
        ]

        failed = [
            r for r in subset
            if not r["top1"]
        ]

        resemblance_failures[policy][
            str(length)
        ] = {
            "high_resemblance_queries": len(subset),
            "failures": len(failed),
            "conditional_failure_rate": (
                len(failed) / len(subset)
                if subset else None
            ),
        }

    print(
        f"{policy:<16}"
        + "".join(
            f"{resemblance_failures[policy][str(k)]['failures']:>12}"
            for k in LENGTHS
        )
    )

write_json(
    "high-resemblance-failures.json",
    resemblance_failures,
)

write_json(
    "reference-diagnostics.json",
    reference_diagnostics,
)


audit = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "manuscripts": len(document_ids),
    "reference_partitions": len(partitions),
    "seeds": list(SEEDS),
    "policies": list(POLICIES),
    "lengths": list(LENGTHS),
    "geometries": list(GEOMETRIES),
    "retrieval_evaluations": len(rows),
    "query_reference_comparisons": (
        len(rows) * len(document_ids)
    ),
    "original_cosine_baseline_reproduced": True,
    "source_token_overlap_excluded": True,
    "background_norms": background_norms,
    "population_sha256": population_hash,
    "reference_partitions_sha256": file_hash(
        partition_path
    ),
    "document_index_sha256": file_hash(
        index_path
    ),
    "analysis_code_sha256": file_hash(
        Path(__file__)
    ),
    "reference_run_identity": (
        manifest["run_identity"]
    ),
    "bootstrap_replicates": BOOTSTRAPS,
    "limitations": [
        "Single-author interconnected corpus.",
        "Restricted to 201 longer manuscripts.",
        "Held-out references are contiguous blocks.",
        "Source-token separation is not semantic independence.",
        "Chunk budgets do not ensure equal unique-token counts.",
        "Corpus centring occurs after pooling.",
        "Centring uses the held-out reference population.",
        "Selection orders are fixed across evaluation geometries.",
        "Equivalent budgets use isotonic interpolation.",
        "Equivalent budgets are not extrapolated.",
        "Bootstrap intervals are descriptive.",
        "Retrieval does not establish claim preservation.",
    ],
}

write_json(
    "analysis-summary.json",
    audit,
)

print("\nCOMPLETE")
print("=" * 78)

print(json.dumps(audit, indent=2))

print("Output:", OUTPUT)
