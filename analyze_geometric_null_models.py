"""Statistical and structural controls for representation scaling."""

import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from corpus_configuration import inventory_directory


VERSION = "geometric-null-models-v1"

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

LENGTHS = (1, 2, 4, 8, 16)
RANDOM_REPLICATES = 64
BOOTSTRAPS = 10000

POLICIES = (
    "random",
    "contiguous",
    "distributed",
    "boundary",
    "centrality",
    "diversity",
    "coverage",
)

CONDITIONS = (
    "original",
    "global_shuffle",
    "section_shuffle",
    "isotropic",
    "covariance_matched",
    "corpus_centred",
)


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

    norm = np.linalg.norm(
        x, axis=-1, keepdims=True
    )

    if (
        not np.isfinite(norm).all()
        or np.any(norm <= 1e-12)
    ):
        raise ValueError("Invalid vector norm")

    return x / norm


def cosine(a, b):
    return float(np.clip(
        np.dot(a, b), -1, 1
    ))


def rng_for(doc, seed, purpose):
    digest = hashlib.sha256(
        f"{doc}:{seed}:{purpose}".encode()
    ).digest()

    return np.random.default_rng(
        int.from_bytes(digest[:8], "big")
    )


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
        "maximum": float(x.max()),
    }


def paired_effect(a, b):
    delta = (
        np.asarray(a, dtype=np.float64)
        - np.asarray(b, dtype=np.float64)
    )

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0, len(delta),
        size=(BOOTSTRAPS, len(delta)),
    )

    means = delta[indices].mean(axis=1)

    return {
        **describe(delta),
        "bootstrap_mean_ci95": [
            float(v) for v in
            np.percentile(means, [2.5, 97.5])
        ],
        "positive_fraction": float(
            np.mean(delta > 0)
        ),
    }


def covariance_trace(x):
    residuals = x - x.mean(axis=0)

    return float(
        np.sum(residuals ** 2)
        / (len(x) - 1)
    )


def theoretical_prediction(x, length):
    n = len(x)

    mean = x.mean(axis=0)
    norm = np.linalg.norm(mean)
    direction = normalize(mean)

    residuals = x - mean

    total_variance = (
        np.sum(residuals ** 2)
        / (n - 1)
    )

    parallel_variance = (
        np.sum(
            (residuals @ direction) ** 2
        ) / (n - 1)
    )

    perpendicular_variance = max(
        0.0,
        total_variance - parallel_variance,
    )

    correction = (
        1.0 / length - 1.0 / n
    )

    predicted = (
        1.0
        - perpendicular_variance
        * correction
        / (2.0 * norm ** 2)
    )

    return float(predicted)


def isotropic_candidates(x, rng):
    """Match the pre-normalization mean and residual energy."""

    n, dimension = x.shape

    mean = x.mean(axis=0)

    variance = covariance_trace(x)

    noise = rng.normal(
        size=(n, dimension)
    )

    noise -= noise.mean(axis=0)

    observed = covariance_trace(noise)

    noise *= np.sqrt(
        variance / observed
    )

    return normalize(mean + noise)


def covariance_candidates(x, rng):
    """Gaussian residuals with empirical expected covariance.

    Avoid constructing a dense 768 x 768 covariance
    matrix or performing an eigendecomposition.
    """

    n = len(x)

    mean = x.mean(axis=0)
    residuals = x - mean

    weights = rng.normal(
        size=(n, n)
    )

    noise = (
        weights @ residuals
        / np.sqrt(n - 1)
    )

    return normalize(mean + noise)


def synthetic_diagnostics(original, synthetic):
    a = original.mean(axis=0)
    b = synthetic.mean(axis=0)

    return {
        "original_mean_norm": float(
            np.linalg.norm(a)
        ),
        "synthetic_mean_norm": float(
            np.linalg.norm(b)
        ),
        "mean_direction_agreement": cosine(
            normalize(a),
            normalize(b),
        ),
        "original_covariance_trace": (
            covariance_trace(original)
        ),
        "synthetic_covariance_trace": (
            covariance_trace(synthetic)
        ),
    }


def geometric_orders(x):
    """Recompute geometry-guided policies on transformed data."""

    similarity = np.clip(
        x @ x.T, -1, 1
    )

    centroid = normalize(
        x.mean(axis=0)
    )

    centrality = np.argsort(
        -(x @ centroid),
        kind="stable",
    )[:max(LENGTHS)].tolist()

    first = int(np.argmax(
        similarity.mean(axis=0)
    ))

    diversity = [first]

    nearest = similarity[:, first].copy()

    while len(diversity) < max(LENGTHS):
        scores = nearest.copy()
        scores[diversity] = np.inf

        j = int(np.argmin(scores))
        diversity.append(j)

        nearest = np.maximum(
            nearest, similarity[:, j]
        )

    coverage = [first]

    covered = similarity[:, first].copy()

    while len(coverage) < max(LENGTHS):
        gains = np.maximum(
            similarity - covered[:, None],
            0.0,
        ).mean(axis=0)

        gains[coverage] = -np.inf

        j = int(np.argmax(gains))
        coverage.append(j)

        covered = np.maximum(
            covered, similarity[:, j]
        )

    return {
        "centrality": centrality,
        "diversity": diversity,
        "coverage": coverage,
    }


def shuffled_candidates(x, sections, rng):
    result = x.copy()

    for section in sorted(set(sections)):
        indices = np.array([
            i for i, value in enumerate(sections)
            if value == section
        ])

        result[indices] = x[
            rng.permutation(indices)
        ]

    return result


manifest = read_json(
    RUN / "run-manifest.json"
)

index_path = RUN / "full/document-index.json"

index = read_json(index_path)

population_path = ROOT / "selected-manuscripts.json"

assert (
    file_hash(population_path)
    == manifest["population_sha256"]
)

partition_path = (
    PREVIOUS / "reference-partitions.json"
)

partitions = read_json(partition_path)

previous_summary = read_json(
    PREVIOUS / "analysis-summary.json"
)

assert (
    previous_summary["reference_run_identity"]
    == manifest["run_identity"]
)

assert (
    previous_summary["population_sha256"]
    == manifest["population_sha256"]
)

by_document = defaultdict(list)

for partition in partitions:
    by_document[
        partition["document_id"]
    ].append(partition)

assert len(by_document) == 201
assert len(partitions) == 1005


# Load and verify the original vector checkpoints.

vectors_by_document = {}
records_by_document = {}

for record in index:
    doc = record["document_id"]

    assert (
        record["run_identity"]
        == manifest["run_identity"]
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
        x = data["chunks"].astype(
            np.float64
        )

    assert x.shape == (
        record["chunk_count"], 768
    )

    assert np.isfinite(x).all()

    assert np.allclose(
        np.linalg.norm(x, axis=1),
        1.0,
        atol=1e-5,
    )

    vectors_by_document[doc] = x
    records_by_document[doc] = record


# Equal manuscript weighting for the background mean.
# Leave the entire evaluated manuscript out when
# calculating its background vector.

document_means = {
    doc: x.mean(axis=0)
    for doc, x in vectors_by_document.items()
}

mean_sum = np.sum(
    list(document_means.values()),
    axis=0,
)

background_norms = []
rows = []
theory_rows = []
diagnostics = []

print("\nGEOMETRIC NULL-MODEL EXPERIMENT")
print("=" * 78)

with threadpool_limits(limits=2):

    for number, doc in enumerate(
        sorted(by_document), 1
    ):
        x = vectors_by_document[doc]
        record = records_by_document[doc]

        background = (
            mean_sum - document_means[doc]
        ) / (len(document_means) - 1)

        background_norms.append(
            float(np.linalg.norm(background))
        )

        centred = normalize(
            x - background
        )

        for partition in by_document[doc]:
            seed = partition["seed"]

            candidate = partition[
                "candidate_indices"
            ]

            reference = partition[
                "reference_indices"
            ]

            assert not (
                set(candidate) & set(reference)
            )

            assert len(candidate) >= max(LENGTHS)

            # Revalidate source-token separation.

            for i in candidate:
                a = record["chunks"][i]

                for j in reference:
                    b = record["chunks"][j]

                    overlap = (
                        a["section"] == b["section"]
                        and a["token_start"] < b["token_end"]
                        and b["token_start"] < a["token_end"]
                    )

                    assert not overlap

            original = x[candidate]

            reference_vector = normalize(
                x[reference].mean(axis=0)
            )

            centred_reference = normalize(
                centred[reference].mean(axis=0)
            )

            sections = [
                record["chunks"][i]["section"]
                for i in candidate
            ]

            local_index = {
                original_index: local
                for local, original_index
                in enumerate(candidate)
            }

            original_orders = {
                policy: [
                    local_index[i]
                    for i in order
                ]
                for policy, order
                in partition[
                    "selection_orders"
                ].items()
            }

            rng = rng_for(
                doc, seed, "global-shuffle"
            )

            permutation = rng.permutation(
                len(candidate)
            )

            global_shuffle = original[
                permutation
            ]

            section_shuffle = shuffled_candidates(
                original,
                sections,
                rng_for(
                    doc, seed, "section-shuffle"
                ),
            )

            isotropic = isotropic_candidates(
                original,
                rng_for(
                    doc, seed, "isotropic"
                ),
            )

            covariance = covariance_candidates(
                original,
                rng_for(
                    doc, seed, "covariance"
                ),
            )

            transformed = {
                "original": original,
                "global_shuffle": global_shuffle,
                "section_shuffle": section_shuffle,
                "isotropic": isotropic,
                "covariance_matched": covariance,
                "corpus_centred": centred[candidate],
            }

            for condition in (
                "isotropic",
                "covariance_matched",
            ):
                diagnostics.append({
                    "document_id": doc,
                    "seed": seed,
                    "condition": condition,
                    **synthetic_diagnostics(
                        original,
                        transformed[condition],
                    ),
                })

            # Common random sampling orders across
            # conditions reduce Monte Carlo variation.

            rng = rng_for(
                doc, seed, "monte-carlo"
            )

            random_orders = np.stack([
                rng.permutation(
                    len(candidate)
                )[:max(LENGTHS)]
                for _ in range(
                    RANDOM_REPLICATES
                )
            ])

            for condition, y in transformed.items():

                target = (
                    centred_reference
                    if condition == "corpus_centred"
                    else reference_vector
                )

                candidate_mean = normalize(
                    y.mean(axis=0)
                )

                # Preserve the exact original policy
                # orders for the baseline condition.

                orders = {
                    policy: order.copy()
                    for policy, order
                    in original_orders.items()
                }

                if condition != "original":
                    orders.update(
                        geometric_orders(y)
                    )

                for policy in POLICIES:
                    order = orders[policy]

                    for length in LENGTHS:
                        selected = order[:length]

                        representation = normalize(
                            y[selected].mean(axis=0)
                        )

                        rows.append({
                            "document_id": doc,
                            "seed": seed,
                            "condition": condition,
                            "policy": policy,
                            "chunks": length,
                            "heldout_agreement": cosine(
                                representation,
                                target,
                            ),
                            "candidate_agreement": cosine(
                                representation,
                                candidate_mean,
                            ),
                        })

                # Compare the parameter-free theoretical
                # prediction against Monte Carlo sampling.

                for length in LENGTHS:
                    sampled = y[
                        random_orders[:, :length]
                    ]

                    representations = normalize(
                        sampled.mean(axis=1)
                    )

                    empirical_candidate = np.clip(
                        representations @ candidate_mean,
                        -1, 1,
                    )

                    empirical_heldout = np.clip(
                        representations @ target,
                        -1, 1,
                    )

                    predicted = theoretical_prediction(
                        y, length
                    )

                    observed = float(
                        empirical_candidate.mean()
                    )

                    theory_rows.append({
                        "document_id": doc,
                        "seed": seed,
                        "condition": condition,
                        "chunks": length,
                        "predicted_candidate_agreement": (
                            predicted
                        ),
                        "observed_candidate_agreement": (
                            observed
                        ),
                        "observed_heldout_agreement": float(
                            empirical_heldout.mean()
                        ),
                        "candidate_reference_agreement": cosine(
                            candidate_mean,
                            target,
                        ),
                        "prediction_error": (
                            observed - predicted
                        ),
                        "absolute_prediction_error": abs(
                            observed - predicted
                        ),
                    })

        if number % 25 == 0 or number == 201:
            print(
                f"{number}/201 manuscripts | "
                f"{len(rows)} policy evaluations",
                flush=True,
            )


def write_csv(name, records):
    with (
        OUTPUT / name
    ).open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


write_csv(
    "policy-evaluations.csv",
    rows,
)

write_csv(
    "theoretical-predictions.csv",
    theory_rows,
)

write_json(
    "synthetic-diagnostics.json",
    diagnostics,
)


# Average reference partitions within each manuscript.

grouped = defaultdict(list)

for row in rows:
    grouped[
        row["document_id"],
        row["condition"],
        row["policy"],
        row["chunks"],
    ].append(row)


document_ids = sorted(by_document)


def policy_values(condition, policy, length):
    return np.array([
        np.mean([
            r["heldout_agreement"]
            for r in grouped[
                doc, condition, policy, length
            ]
        ])
        for doc in document_ids
    ])


# Confirm that the original condition reproduces
# the preceding experiment.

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

        observed = policy_values(
            "original", policy, length
        ).mean()

        assert np.isclose(
            observed,
            expected,
            atol=1e-8,
            rtol=0,
        ), (
            policy, length, observed, expected
        )


scaling = {}

print("\nSCALING UNDER GEOMETRIC CONTROLS")
print("=" * 78)

for condition in CONDITIONS:
    print(f"\n{condition.upper()}")

    scaling[condition] = {}

    for policy in POLICIES:
        scaling[condition][policy] = {
            str(length): describe(
                policy_values(
                    condition, policy, length
                )
            )
            for length in LENGTHS
        }

        print(
            f"{policy:<16}"
            + "".join(
                f"{scaling[condition][policy][str(k)]['mean']:>12.6f}"
                for k in LENGTHS
            )
        )

write_json(
    "control-scaling-summary.json",
    scaling,
)


# Effects of disrupting positional organisation.

shuffle_effects = {}

print("\nORIGINAL MINUS SHUFFLED")
print("=" * 78)

for condition in (
    "global_shuffle",
    "section_shuffle",
):
    shuffle_effects[condition] = {}

    for policy in (
        "contiguous",
        "distributed",
        "boundary",
    ):
        effects = {}

        for length in LENGTHS:
            effects[str(length)] = paired_effect(
                policy_values(
                    "original", policy, length
                ),
                policy_values(
                    condition, policy, length
                ),
            )

        shuffle_effects[
            condition
        ][policy] = effects

        print(
            f"{condition:<18} "
            f"{policy:<13}"
            + "".join(
                f"{effects[str(k)]['mean']:>+11.6f}"
                for k in LENGTHS
            )
        )

write_json(
    "shuffle-effects.json",
    shuffle_effects,
)


# Theoretical prediction errors, averaged within
# manuscripts before population aggregation.

theory_grouped = defaultdict(list)

for row in theory_rows:
    theory_grouped[
        row["document_id"],
        row["condition"],
        row["chunks"],
    ].append(row)


def theory_values(condition, length, metric):
    return np.array([
        np.mean([
            r[metric]
            for r in theory_grouped[
                doc, condition, length
            ]
        ])
        for doc in document_ids
    ])


theory_summary = {}

print("\nFINITE-POPULATION NULL MODEL")
print("=" * 78)

for condition in CONDITIONS:
    theory_summary[condition] = {}

    print(f"\n{condition.upper()}")

    for length in LENGTHS:
        result = {}

        for metric in (
            "predicted_candidate_agreement",
            "observed_candidate_agreement",
            "observed_heldout_agreement",
            "candidate_reference_agreement",
            "prediction_error",
            "absolute_prediction_error",
        ):
            result[metric] = describe(
                theory_values(
                    condition, length, metric
                )
            )

        theory_summary[
            condition
        ][str(length)] = result

        print(
            f"k={length:<3} "
            f"predicted="
            f"{result['predicted_candidate_agreement']['mean']:.6f} "
            f"observed="
            f"{result['observed_candidate_agreement']['mean']:.6f} "
            f"error="
            f"{result['prediction_error']['mean']:+.6f} "
            f"MAE="
            f"{result['absolute_prediction_error']['mean']:.6f}"
        )

write_json(
    "theoretical-summary.json",
    theory_summary,
)


# Compare policy advantages before and after
# removing the common corpus direction.

centred_effects = {}

print("\nPOLICY ADVANTAGES AFTER CORPUS CENTRING")
print("=" * 78)

for policy in POLICIES:
    if policy == "random":
        continue

    centred_effects[policy] = {}

    for length in LENGTHS:
        raw_advantage = (
            policy_values(
                "original", policy, length
            )
            - policy_values(
                "original", "random", length
            )
        )

        centred_advantage = (
            policy_values(
                "corpus_centred", policy, length
            )
            - policy_values(
                "corpus_centred", "random", length
            )
        )

        centred_effects[
            policy
        ][str(length)] = {
            "original_advantage": describe(
                raw_advantage
            ),
            "centred_advantage": describe(
                centred_advantage
            ),
            "change_in_advantage": paired_effect(
                centred_advantage,
                raw_advantage,
            ),
        }

    print(
        f"{policy:<16}"
        + "".join(
            f"{centred_effects[policy][str(k)]['centred_advantage']['mean']:>+12.6f}"
            for k in LENGTHS
        )
    )

write_json(
    "corpus-centred-effects.json",
    centred_effects,
)


# Synthetic geometry diagnostics.

diagnostic_summary = {}

print("\nSYNTHETIC GEOMETRY DIAGNOSTICS")
print("=" * 78)

for condition in (
    "isotropic",
    "covariance_matched",
):
    subset = [
        r for r in diagnostics
        if r["condition"] == condition
    ]

    result = {
        metric: describe([
            r[metric] for r in subset
        ])
        for metric in (
            "original_mean_norm",
            "synthetic_mean_norm",
            "mean_direction_agreement",
            "original_covariance_trace",
            "synthetic_covariance_trace",
        )
    }

    diagnostic_summary[condition] = result

    print(f"\n{condition}")

    for metric, value in result.items():
        print(
            f"  {metric:<35}"
            f"{value['mean']:.6f}"
        )

write_json(
    "synthetic-diagnostic-summary.json",
    diagnostic_summary,
)


summary = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "manuscripts": len(document_ids),
    "reference_partitions": len(partitions),
    "conditions": list(CONDITIONS),
    "policies": list(POLICIES),
    "lengths": list(LENGTHS),
    "policy_evaluations": len(rows),
    "theoretical_evaluations": len(theory_rows),
    "random_replicates_per_condition": (
        RANDOM_REPLICATES
    ),
    "background_mean_norm": describe(
        background_norms
    ),
    "original_baseline_reproduced": True,
    "reference_run_identity": (
        manifest["run_identity"]
    ),
    "population_sha256": file_hash(
        population_path
    ),
    "reference_partitions_sha256": file_hash(
        partition_path
    ),
    "document_index_sha256": file_hash(
        index_path
    ),
    "analysis_code_sha256": file_hash(
        Path(__file__)
    ),
    "limitations": [
        "Single-author interconnected corpus.",
        "Long-manuscript eligibility restriction.",
        "Finite-population approximation is second order.",
        "Synthetic moment matching precedes normalization.",
        "Synthetic vectors need not lie on the text manifold.",
        "Shuffling disrupts position but preserves vector geometry.",
        "Corpus centring changes the evaluation geometry.",
        "Background mean is estimated from other corpus manuscripts.",
        "Bootstrap intervals are descriptive.",
        "Geometric agreement is not semantic ground truth.",
    ],
}

write_json(
    "analysis-summary.json",
    summary,
)

print("\nCOMPLETE")
print("=" * 78)

print(json.dumps(summary, indent=2))

print("Output:", OUTPUT)
