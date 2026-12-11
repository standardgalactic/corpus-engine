"""Contrast-specific geometric evaluation of conditions A-L."""

import json
from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
)
from threadpoolctl import threadpool_limits

from corpus_configuration import inventory_directory
from corpus_engine.tokenization import file_sha256
from generate_fulltext_embeddings import write_json


VERSION = "comparative-geometry-v1"

ROOT = inventory_directory()
BASE = ROOT / "representations"

TEXTUAL = (
    BASE / "representation-embeddings-v1"
    / "2a7e0543412efe6b"
)

FULLTEXT = (
    BASE / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0"
)

OUTPUT = ROOT / "comparative-analysis" / VERSION
OUTPUT.mkdir(parents=True, exist_ok=True)

CONDITIONS = (
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "I2", "J1", "J2", "K", "L",
)

SEEDS = (42, 137, 271, 577, 997)
RANDOM_CONDITIONS = {"J1", "J2"}

NEIGHBOURHOODS = (5, 10, 20, 50)
RESOLUTIONS = (10, 20, 30, 50)

POOLING = (
    "normalized_mean",
    "componentwise_max",
    "section_balanced_mean",
)

# Positive effects favour the first condition.

CONTRASTS = [
    ("C", "D", 456),
    ("E", "J1", 354),
    ("F", "J1", 240),
    ("I", "I2", 125),
    ("I", "J2", 436),
    ("J2", "J1", 432),
    ("K", "B", 100),
    ("H", "G", 456),
]

EXPECTED = {
    "A": 456,
    "B": 456,
    "C": 456,
    "D": 456,
    "E": 360,
    "F": 242,
    "G": 456,
    "H": 456,
    "I": 447,
    "I2": 125,
    "J1": 2273,
    "J2": 2196,
    "K": 100,
}

BOOTSTRAPS = 10000
BOOTSTRAP_SEED = 42


def read_json(path):
    return json.loads(path.read_text())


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
        "p25": float(np.percentile(x, 25)),
        "p75": float(np.percentile(x, 75)),
        "p95": float(np.percentile(x, 95)),
        "maximum": float(x.max()),
    }


def validate(matrix, n):
    assert matrix.shape == (n, 768)
    assert np.isfinite(matrix).all()
    assert np.allclose(
        np.linalg.norm(matrix, axis=1),
        1.0,
        atol=1e-5,
    )


def correlation(a, b):
    rho = spearmanr(a, b).statistic

    return (
        float(rho)
        if np.isfinite(rho)
        else None
    )


def paired_effect(a, b):
    delta = (
        np.asarray(a, dtype=np.float64)
        - np.asarray(b, dtype=np.float64)
    )

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    indices = rng.integers(
        0, len(delta),
        size=(BOOTSTRAPS, len(delta)),
    )

    bootstrap = delta[indices].mean(axis=1)
    sd = delta.std(ddof=1)

    return {
        **describe(delta),
        "bootstrap_mean_ci95": [
            float(v) for v in
            np.percentile(bootstrap, [2.5, 97.5])
        ],
        "standardized_paired_effect": (
            float(delta.mean() / sd)
            if sd > 0 else None
        ),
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


# Load and validate run identities.

text_manifest = read_json(
    TEXTUAL / "run-manifest.json"
)

full_manifest = read_json(
    FULLTEXT / "run-manifest.json"
)

assert (
    text_manifest["reference_run_identity"]
    == full_manifest["run_identity"]
)

for key in (
    "population_sha256",
    "embedding",
    "tokenizer_sha256",
    "chunk_size",
    "overlap",
):
    assert text_manifest[key] == full_manifest[key]


text_index = read_json(
    TEXTUAL / "full/representation-index.json"
)

full_index = read_json(
    FULLTEXT / "full/document-index.json"
)

selected_path = ROOT / "selected-manuscripts.json"

assert (
    file_sha256(selected_path)
    == full_manifest["population_sha256"]
)

selected = read_json(selected_path)

population = {
    r["document_id"]: r for r in selected
}

assert len(selected) == len(population) == 456

assert len({
    r["leakage_group_id"] for r in selected
}) == 456


with np.load(
    TEXTUAL / "full/representation-embeddings.npz",
    allow_pickle=False,
) as data:
    text_matrix = data["normalized_mean"].copy()

with np.load(
    FULLTEXT / "full/document-embeddings.npz",
    allow_pickle=False,
) as data:
    full_matrices = {
        p: data[p].copy()
        for p in POOLING
    }

assert len(text_index) == 8479
assert len(full_index) == 456

validate(text_matrix, 8479)

for matrix in full_matrices.values():
    validate(matrix, 456)


# Index each accepted representation.

lookup = defaultdict(dict)

counts = Counter()

assert sorted(
    r["matrix_row"] for r in text_index
) == list(range(8479))

for record in text_index:
    doc = record["document_id"]
    condition = record["condition"]
    seed = record["random_seed"]

    assert doc in population

    assert (
        record["run_identity"]
        == text_manifest["run_identity"]
    )

    assert (
        record["leakage_group_id"]
        == population[doc]["leakage_group_id"]
    )

    if condition in RANDOM_CONDITIONS:
        assert seed in SEEDS
    else:
        assert seed is None

    key = (doc, seed)

    assert key not in lookup[condition]

    lookup[condition][key] = record
    counts[condition] += 1

assert dict(counts) == EXPECTED

full_lookup = {}

for row, record in enumerate(full_index):
    doc = record["document_id"]

    assert doc not in full_lookup
    assert doc in population

    assert (
        record["run_identity"]
        == full_manifest["run_identity"]
    )

    assert (
        record["leakage_group_id"]
        == population[doc]["leakage_group_id"]
    )

    full_lookup[doc] = row

assert set(full_lookup) == set(population)


# Determine strict document availability.

available = {}

for condition in CONDITIONS:

    if condition == "L":
        available[condition] = set(population)

    elif condition in RANDOM_CONDITIONS:
        available[condition] = {
            doc for doc in population
            if all(
                (doc, seed) in lookup[condition]
                for seed in SEEDS
            )
        }

    else:
        available[condition] = {
            doc for doc in population
            if (doc, None) in lookup[condition]
        }


def common_documents(*conditions):
    return sorted(set.intersection(
        *(available[c] for c in conditions)
    ))


def replicate_seeds(*conditions):
    return (
        SEEDS
        if any(
            c in RANDOM_CONDITIONS
            for c in conditions
        )
        else (None,)
    )


def get_matrix(
    condition,
    documents,
    seed=None,
    pooling="normalized_mean",
):
    if condition == "L":
        return full_matrices[pooling][[
            full_lookup[doc]
            for doc in documents
        ]]

    actual_seed = (
        seed
        if condition in RANDOM_CONDITIONS
        else None
    )

    return text_matrix[[
        lookup[condition][
            doc, actual_seed
        ]["matrix_row"]
        for doc in documents
    ]]


def token_counts(condition, documents):
    if condition == "L":
        return None

    seeds = replicate_seeds(condition)

    return np.mean([
        [
            lookup[condition][
                doc, seed
            ]["source_token_count"]
            for doc in documents
        ]
        for seed in seeds
    ], axis=0)


def neighbour_indices(similarity):
    masked = similarity.copy()
    np.fill_diagonal(masked, -np.inf)

    return np.argsort(
        -masked,
        axis=1,
        kind="stable",
    )


def geometric_metrics(a, b):
    n = len(a)

    cosine = np.clip(
        np.sum(a * b, axis=1),
        -1.0, 1.0,
    )

    sa = a @ a.T
    sb = b @ b.T

    triangle = np.triu_indices(n, k=1)

    na = neighbour_indices(sa)
    nb = neighbour_indices(sb)

    overlaps = {}

    for k in NEIGHBOURHOODS:
        if k >= n:
            continue

        overlaps[str(k)] = np.array([
            len(
                set(na[i, :k])
                & set(nb[i, :k])
            ) / k
            for i in range(n)
        ])

    return {
        "cosine": cosine,
        "global_spearman": correlation(
            sa[triangle], sb[triangle]
        ),
        "neighbourhood": overlaps,
    }


def evaluate_pair(
    a, b, documents,
    pooling="normalized_mean",
):
    seeds = replicate_seeds(a, b)
    runs = []

    for seed in seeds:
        ma = get_matrix(
            a, documents, seed, pooling
        )

        mb = get_matrix(
            b, documents, seed, pooling
        )

        metrics = geometric_metrics(ma, mb)

        runs.append(metrics)

    cosine_runs = np.stack([
        r["cosine"] for r in runs
    ])

    cosine = cosine_runs.mean(axis=0)

    overlaps = {
        k: np.mean([
            r["neighbourhood"][k]
            for r in runs
        ], axis=0)
        for k in runs[0]["neighbourhood"]
    }

    global_rhos = [
        r["global_spearman"] for r in runs
    ]

    finite_rhos = [
        v for v in global_rhos
        if v is not None
    ]

    summary = {
        "documents": len(documents),
        "document_pairs": (
            len(documents)
            * (len(documents) - 1) // 2
        ),
        "replicate_seeds": list(seeds),
        "cosine": describe(cosine),
        "global_spearman_mean": (
            float(np.mean(finite_rhos))
            if finite_rhos else None
        ),
        "global_spearman_by_seed": global_rhos,
        "neighbourhood": {
            k: describe(values)
            for k, values in overlaps.items()
        },
        "random_neighbourhood_baseline": {
            k: int(k) / (len(documents) - 1)
            for k in overlaps
        },
        "replicate_results": [
            {
                "seed": seed,
                "cosine_mean": float(
                    run["cosine"].mean()
                ),
                "global_spearman": (
                    run["global_spearman"]
                ),
                "neighbourhood_means": {
                    k: float(v.mean())
                    for k, v in
                    run["neighbourhood"].items()
                },
            }
            for seed, run in zip(seeds, runs)
        ],
    }

    if len(seeds) > 1:
        summary["within_document_seed_sd"] = (
            describe(
                cosine_runs.std(
                    axis=0, ddof=1
                )
            )
        )

    return summary, cosine, overlaps


# Evaluate all 91 condition pairs on their own
# common populations.

pairwise = {}

print("\nALL-CONDITION PAIRWISE GEOMETRY")
print("=" * 78)

for a, b in combinations(CONDITIONS, 2):
    documents = common_documents(a, b)

    result, _, _ = evaluate_pair(
        a, b, documents
    )

    key = f"{a}:{b}"

    pairwise[key] = result

    print(
        f"{key:<10} "
        f"n={len(documents):>3} "
        f"cos={result['cosine']['mean']:.6f} "
        f"rho={result['global_spearman_mean']:.6f}",
        flush=True,
    )

write_json(
    OUTPUT / "pairwise-geometry.json",
    pairwise,
)


# Evaluate every condition against each full-text
# pooling reference on its strict available population.

reference_agreement = {}

print("\nFULL-TEXT REFERENCE AGREEMENT")
print("=" * 78)

for pooling in POOLING:
    reference_agreement[pooling] = {}

    print(f"\n{pooling}")

    for condition in CONDITIONS[:-1]:
        documents = common_documents(
            condition, "L"
        )

        result, _, _ = evaluate_pair(
            condition, "L",
            documents, pooling,
        )

        reference_agreement[pooling][
            condition
        ] = result

        print(
            f"{condition:<5} "
            f"n={len(documents):>3} "
            f"cos={result['cosine']['mean']:.6f} "
            f"rho={result['global_spearman_mean']:.6f}",
            flush=True,
        )

write_json(
    OUTPUT / "reference-agreement.json",
    reference_agreement,
)


# Principal paired contrasts.
#
# Both conditions and the reference are evaluated
# on exactly the same document population.

contrasts = {}
document_results = []

print("\nPRINCIPAL PAIRED CONTRASTS")
print("=" * 78)

for a, b, expected in CONTRASTS:
    documents = common_documents(a, b, "L")

    assert len(documents) == expected, (
        a, b, len(documents), expected
    )

    key = f"{a}-{b}"

    ta = token_counts(a, documents)
    tb = token_counts(b, documents)

    contrast = {
        "first_condition": a,
        "second_condition": b,
        "documents": len(documents),
        "document_ids": documents,
        "first_token_counts": describe(ta),
        "second_token_counts": describe(tb),
        "token_difference": describe(ta - tb),
        "pooling_results": {},
    }

    for pooling in POOLING:
        sa, ca, na = evaluate_pair(
            a, "L", documents, pooling
        )

        sb, cb, nb = evaluate_pair(
            b, "L", documents, pooling
        )

        effect = paired_effect(ca, cb)

        contrast["pooling_results"][pooling] = {
            "first_agreement": sa,
            "second_agreement": sb,
            "cosine_effect": effect,
            "global_spearman_difference": (
                sa["global_spearman_mean"]
                - sb["global_spearman_mean"]
            ),
            "neighbourhood_effects": {
                k: paired_effect(na[k], nb[k])
                for k in na
            },
            "token_difference_vs_cosine_effect": (
                correlation(ta - tb, ca - cb)
            ),
        }

        for i, doc in enumerate(documents):
            document_results.append({
                "contrast": key,
                "pooling": pooling,
                "document_id": doc,
                "leakage_group_id": (
                    population[doc][
                        "leakage_group_id"
                    ]
                ),
                "title": population[doc]["title"],
                "first_tokens": float(ta[i]),
                "second_tokens": float(tb[i]),
                "first_cosine": float(ca[i]),
                "second_cosine": float(cb[i]),
                "cosine_difference": float(
                    ca[i] - cb[i]
                ),
                "neighbourhood_differences": {
                    k: float(na[k][i] - nb[k][i])
                    for k in na
                },
            })

        print(
            f"{key:<8} "
            f"{pooling:<23} "
            f"n={len(documents):>3} "
            f"delta={effect['mean']:+.6f} "
            f"positive={effect['positive_fraction']:.2%}",
            flush=True,
        )

    contrasts[key] = contrast

write_json(
    OUTPUT / "paired-contrasts.json",
    contrasts,
)

write_json(
    OUTPUT / "document-contrast-results.json",
    document_results,
)


# Clustering agreement on matched populations.
#
# Ordinary K-means on normalized embeddings.
# These are not spherical K-means fits.

def cluster_labels(matrix, k):
    return KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20,
        max_iter=500,
    ).fit_predict(matrix)


clustering = {}

print("\nCLUSTERING AGREEMENT")
print("=" * 78)

# Limit numerical-library thread oversubscription.

with threadpool_limits(limits=2):

    for a, b, expected in CONTRASTS:
        documents = common_documents(a, b, "L")
        key = f"{a}-{b}"

        reference = get_matrix("L", documents)

        clustering[key] = {}

        for k in RESOLUTIONS:
            if k >= len(documents):
                continue

            labels_l = cluster_labels(
                reference, k
            )

            result = {}

            for condition in (a, b):
                runs = []

                for seed in replicate_seeds(
                    condition
                ):
                    matrix = get_matrix(
                        condition,
                        documents,
                        seed,
                    )

                    labels = cluster_labels(
                        matrix, k
                    )

                    runs.append({
                        "seed": seed,
                        "ari": float(
                            adjusted_rand_score(
                                labels_l, labels
                            )
                        ),
                        "ami": float(
                            adjusted_mutual_info_score(
                                labels_l, labels
                            )
                        ),
                        "observed_clusters": len(
                            set(labels)
                        ),
                    })

                result[condition] = {
                    "ari_mean": float(np.mean([
                        r["ari"] for r in runs
                    ])),
                    "ami_mean": float(np.mean([
                        r["ami"] for r in runs
                    ])),
                    "replicates": runs,
                }

            result["ari_difference"] = (
                result[a]["ari_mean"]
                - result[b]["ari_mean"]
            )

            result["ami_difference"] = (
                result[a]["ami_mean"]
                - result[b]["ami_mean"]
            )

            clustering[key][str(k)] = result

            print(
                f"{key:<8} k={k:<3} "
                f"ARI delta="
                f"{result['ari_difference']:+.5f} "
                f"AMI delta="
                f"{result['ami_difference']:+.5f}",
                flush=True,
            )

        # Preserve completed contrasts during
        # the more expensive clustering stage.

        write_json(
            OUTPUT / "clustering-agreement.json",
            clustering,
        )


# Compact summary for inspection.

summary = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "confirmatory_population_frozen": False,
    "population_size": len(population),
    "conditions": list(CONDITIONS),
    "strict_availability": {
        c: len(available[c])
        for c in CONDITIONS
    },
    "complete_case_documents": len(
        common_documents(*CONDITIONS)
    ),
    "pairwise_comparisons": len(pairwise),
    "reference_pooling_methods": list(POOLING),
    "random_excerpt_seeds": list(SEEDS),
    "neighbourhood_sizes": list(NEIGHBOURHOODS),
    "clustering_resolutions": list(RESOLUTIONS),
    "bootstrap_replicates": BOOTSTRAPS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "textual_run_identity": (
        text_manifest["run_identity"]
    ),
    "fulltext_run_identity": (
        full_manifest["run_identity"]
    ),
    "analysis_code_sha256": file_sha256(
        Path(__file__)
    ),
    "input_sha256": {
        str(path.relative_to(ROOT)): (
            file_sha256(path)
        )
        for path in (
            selected_path,
            TEXTUAL / "run-manifest.json",
            TEXTUAL / "full/representation-index.json",
            TEXTUAL / "full/representation-embeddings.npz",
            FULLTEXT / "run-manifest.json",
            FULLTEXT / "full/document-index.json",
            FULLTEXT / "full/document-embeddings.npz",
        )
    },
    "limitations": [
        "Single-author interconnected corpus.",
        "Contrast-specific selection populations.",
        "Full-text geometry is not semantic ground truth.",
        "Bootstrap intervals are descriptive.",
        "Clustering uses fixed exploratory resolutions.",
        "Random-seed metrics are averaged, not vectors.",
    ],
}

write_json(
    OUTPUT / "analysis-summary.json",
    summary,
)

print("\nFINAL PRIMARY-REFERENCE CONTRASTS")
print("=" * 78)

for key, contrast in contrasts.items():
    result = contrast["pooling_results"][
        "normalized_mean"
    ]

    effect = result["cosine_effect"]
    lo, hi = effect["bootstrap_mean_ci95"]

    print(
        f"{key:<8} "
        f"n={contrast['documents']:>3} "
        f"delta={effect['mean']:+.6f} "
        f"[{lo:+.6f}, {hi:+.6f}] "
        f"positive={effect['positive_fraction']:.2%}"
    )

print("\nOutput:", OUTPUT)
