"""Compare authorial abstracts, generative compression,
length-matched extraction, and full-text geometry."""

import json
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from corpus_configuration import inventory_directory
from generate_fulltext_embeddings import write_json

ROOT = inventory_directory()
BASE = ROOT / "representations"

TEXTUAL = (
    BASE / "representation-embeddings-v1"
    / "2a7e0543412efe6b" / "full"
)

FULLTEXT = (
    BASE / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0" / "full"
)

OUTPUT = ROOT / "comparative-analysis" / "abstract-geometry-v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

CONDITIONS = ("B", "C", "D", "L")
NEIGHBOURHOODS = (5, 10, 20, 50)
BOOTSTRAPS = 10000
SEED = 42


def describe(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "n": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "standard_deviation": float(values.std(ddof=1)),
        "minimum": float(values.min()),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "maximum": float(values.max()),
    }


def row_cosine(a, b):
    return np.clip(
        np.sum(a * b, axis=1),
        -1.0, 1.0,
    )


def paired_effect(a, b):
    delta = np.asarray(a, dtype=np.float64) - b

    rng = np.random.default_rng(SEED)

    indices = rng.integers(
        0, len(delta),
        size=(BOOTSTRAPS, len(delta)),
    )

    means = delta[indices].mean(axis=1)

    sd = delta.std(ddof=1)

    return {
        **describe(delta),
        "bootstrap_mean_ci95": [
            float(x) for x in
            np.percentile(means, [2.5, 97.5])
        ],
        "paired_standardized_effect": (
            float(delta.mean() / sd)
            if sd > 0 else None
        ),
        "positive_fraction": float(np.mean(delta > 0)),
        "negative_fraction": float(np.mean(delta < 0)),
        "tie_fraction": float(np.mean(delta == 0)),
    }


def correlation(a, b):
    rho = spearmanr(a, b).statistic
    return float(rho) if np.isfinite(rho) else None


def validate(matrix, n):
    assert matrix.shape == (n, 768)
    assert np.isfinite(matrix).all()
    assert np.allclose(
        np.linalg.norm(matrix, axis=1),
        1.0, atol=1e-5,
    )


text_index = json.loads(
    (TEXTUAL / "representation-index.json").read_text()
)

full_index = json.loads(
    (FULLTEXT / "document-index.json").read_text()
)

with np.load(
    TEXTUAL / "representation-embeddings.npz",
    allow_pickle=False,
) as data:
    text_matrix = data["normalized_mean"].copy()

with np.load(
    FULLTEXT / "document-embeddings.npz",
    allow_pickle=False,
) as data:
    full_matrix = data["normalized_mean"].copy()

assert len(text_index) == len(text_matrix) == 8479
assert len(full_index) == len(full_matrix) == 456

full_lookup = {
    r["document_id"]: i
    for i, r in enumerate(full_index)
}

assert len(full_lookup) == 456

documents = sorted(full_lookup)
n = len(documents)

metadata = {}
matrices = {}

for condition in ("B", "C", "D"):
    selected = [
        r for r in text_index
        if r["condition"] == condition
    ]

    lookup = {
        r["document_id"]: r for r in selected
    }

    assert len(selected) == len(lookup) == n
    assert set(lookup) == set(documents)

    metadata[condition] = [
        lookup[doc] for doc in documents
    ]

    rows = [
        r["matrix_row"]
        for r in metadata[condition]
    ]

    matrices[condition] = text_matrix[rows]

matrices["L"] = full_matrix[
    [full_lookup[doc] for doc in documents]
]

for matrix in matrices.values():
    validate(matrix, n)

# Verify length matching and leakage-group uniqueness.

assert all(
    c["source_token_count"] == d["source_token_count"]
    for c, d in zip(metadata["C"], metadata["D"])
)

groups = [
    r["leakage_group_id"] for r in metadata["B"]
]

assert len(set(groups)) == n

for i in range(n):
    assert len({
        metadata[c][i]["leakage_group_id"]
        for c in ("B", "C", "D")
    }) == 1

# Individual document geometry.

cosines = {}

for a, b in combinations(CONDITIONS, 2):
    cosines[f"{a}:{b}"] = row_cosine(
        matrices[a], matrices[b]
    )

cosine_summary = {
    key: describe(values)
    for key, values in cosines.items()
}

# Global geometry and local neighbourhoods.

similarities = {
    condition: matrix @ matrix.T
    for condition, matrix in matrices.items()
}

triangle = np.triu_indices(n, k=1)

neighbours = {}

for condition, matrix in similarities.items():
    masked = matrix.copy()
    np.fill_diagonal(masked, -np.inf)

    neighbours[condition] = np.argsort(
        -masked, axis=1, kind="stable"
    )

global_geometry = {}
local_geometry = {}
overlaps = {}

for a, b in combinations(CONDITIONS, 2):
    key = f"{a}:{b}"

    global_geometry[key] = correlation(
        similarities[a][triangle],
        similarities[b][triangle],
    )

    local_geometry[key] = {}

    for k in NEIGHBOURHOODS:
        values = np.array([
            len(
                set(neighbours[a][i, :k])
                & set(neighbours[b][i, :k])
            ) / k
            for i in range(n)
        ])

        overlaps[(key, k)] = values

        local_geometry[key][str(k)] = describe(values)

# Primary paired geometric comparisons.
# Positive differences favour generative compression.

effects = {
    "source_agreement_C_minus_D": paired_effect(
        cosines["B:C"],
        cosines["B:D"],
    ),
    "fulltext_agreement_C_minus_D": paired_effect(
        cosines["C:L"],
        cosines["D:L"],
    ),
    "abstract_to_summary_change": paired_effect(
        cosines["C:L"],
        cosines["B:L"],
    ),
    "abstract_to_excerpt_change": paired_effect(
        cosines["D:L"],
        cosines["B:L"],
    ),
}

neighbourhood_effects = {}

for k in NEIGHBOURHOODS:
    neighbourhood_effects[str(k)] = {
        "source_preservation_C_minus_D": paired_effect(
            overlaps[("B:C", k)],
            overlaps[("B:D", k)],
        ),
        "fulltext_preservation_C_minus_D": paired_effect(
            overlaps[("C:L", k)],
            overlaps[("D:L", k)],
        ),
    }

# Compression and tokenizer sensitivity.

source_tokens = np.array([
    r["source_token_count"] for r in metadata["B"]
])

compressed_tokens = np.array([
    r["source_token_count"] for r in metadata["C"]
])

retention = compressed_tokens / source_tokens

nomic_difference = np.array([
    c["embedding_token_count"]
    - d["embedding_token_count"]
    for c, d in zip(metadata["C"], metadata["D"])
])

source_advantage = (
    cosines["B:C"] - cosines["B:D"]
)

fulltext_advantage = (
    cosines["C:L"] - cosines["D:L"]
)

# Joint outcomes distinguish source preservation
# from full-text agreement.

quadrants = {
    "C_better_on_both": int(np.sum(
        (source_advantage > 0)
        & (fulltext_advantage > 0)
    )),
    "C_better_source_only": int(np.sum(
        (source_advantage > 0)
        & (fulltext_advantage < 0)
    )),
    "C_better_fulltext_only": int(np.sum(
        (source_advantage < 0)
        & (fulltext_advantage > 0)
    )),
    "D_better_on_both": int(np.sum(
        (source_advantage < 0)
        & (fulltext_advantage < 0)
    )),
    "ties_on_either": int(np.sum(
        (source_advantage == 0)
        | (fulltext_advantage == 0)
    )),
}

assert sum(quadrants.values()) == n

# Integrate the previous full-text geometry audit.

geometry_path = (
    FULLTEXT.parent / "geometry-audit"
    / "document-geometry.json"
)

geometry = {
    r["document_id"]: r
    for r in json.loads(geometry_path.read_text())
}

assert set(geometry) == set(documents)

dispersion = np.array([
    geometry[doc]["semantic_dispersion"]
    if geometry[doc]["semantic_dispersion"] is not None
    else np.nan
    for doc in documents
])

valid = np.isfinite(dispersion)

correlations = {
    "retention_vs_C_source_agreement": correlation(
        retention, cosines["B:C"]
    ),
    "retention_vs_D_source_agreement": correlation(
        retention, cosines["B:D"]
    ),
    "retention_vs_C_fulltext_agreement": correlation(
        retention, cosines["C:L"]
    ),
    "retention_vs_D_fulltext_agreement": correlation(
        retention, cosines["D:L"]
    ),
    "retention_vs_source_advantage": correlation(
        retention, source_advantage
    ),
    "retention_vs_fulltext_advantage": correlation(
        retention, fulltext_advantage
    ),
    "source_advantage_vs_fulltext_advantage": correlation(
        source_advantage, fulltext_advantage
    ),
    "nomic_length_difference_vs_fulltext_advantage": correlation(
        nomic_difference, fulltext_advantage
    ),
    "dispersion_vs_B_fulltext_agreement": correlation(
        dispersion[valid], cosines["B:L"][valid]
    ),
    "dispersion_vs_C_fulltext_agreement": correlation(
        dispersion[valid], cosines["C:L"][valid]
    ),
    "dispersion_vs_D_fulltext_agreement": correlation(
        dispersion[valid], cosines["D:L"][valid]
    ),
    "dispersion_vs_fulltext_advantage": correlation(
        dispersion[valid], fulltext_advantage[valid]
    ),
}

records = []

for i, doc in enumerate(documents):
    records.append({
        "document_id": doc,
        "leakage_group_id": groups[i],
        "title": geometry[doc]["title"],
        "source_tokens": int(source_tokens[i]),
        "compressed_tokens": int(compressed_tokens[i]),
        "retention_fraction": float(retention[i]),
        "nomic_C_minus_D_tokens": int(nomic_difference[i]),
        "semantic_dispersion": (
            float(dispersion[i]) if valid[i] else None
        ),
        "cosines": {
            key: float(values[i])
            for key, values in cosines.items()
        },
        "source_advantage_C_minus_D": float(
            source_advantage[i]
        ),
        "fulltext_advantage_C_minus_D": float(
            fulltext_advantage[i]
        ),
        "neighbourhood_overlaps": {
            f"{key}:k={k}": float(values[i])
            for (key, k), values in overlaps.items()
        },
    })

summary = {
    "population_size": n,
    "unique_leakage_groups": len(set(groups)),
    "conditions": CONDITIONS,
    "embedding_dimension": 768,
    "global_pair_count": len(triangle[0]),
    "cosine_agreement": cosine_summary,
    "paired_effects": effects,
    "global_geometry_spearman": global_geometry,
    "neighbourhood_overlap": local_geometry,
    "paired_neighbourhood_effects": neighbourhood_effects,
    "joint_source_fulltext_outcomes": quadrants,
    "compression_retention": describe(retention),
    "nomic_C_minus_D_tokens": describe(nomic_difference),
    "exploratory_correlations": correlations,
    "dispersion_available": int(valid.sum()),
    "bootstrap_replicates": BOOTSTRAPS,
    "bootstrap_seed": SEED,
    "confirmatory_population_frozen": False,
    "analysis_status": "exploratory",
}

write_json(OUTPUT / "document-results.json", records)
write_json(OUTPUT / "analysis-summary.json", summary)

print("\nABSTRACT GEOMETRY COMPARISON")
print("=" * 72)
print("Manuscripts:", n)
print("Document pairs:", len(triangle[0]))

print("\nCOSINE AGREEMENT")

for key, stats in cosine_summary.items():
    print(
        f"{key:<10} "
        f"mean={stats['mean']:.6f} "
        f"median={stats['median']:.6f} "
        f"sd={stats['standard_deviation']:.6f}"
    )

print("\nPAIRED EFFECTS")

for key, stats in effects.items():
    lo, hi = stats["bootstrap_mean_ci95"]

    print(
        f"{key:<40} "
        f"delta={stats['mean']:+.6f} "
        f"CI=[{lo:+.6f}, {hi:+.6f}] "
        f"positive={stats['positive_fraction']:.2%}"
    )

print("\nGLOBAL GEOMETRY")

for key, rho in global_geometry.items():
    print(f"{key:<10} rho={rho:.6f}")

print("\nNEIGHBOURHOOD OVERLAP")

print(f"{'Pair':<10} {'k=5':>10} {'k=10':>10}"
      f" {'k=20':>10} {'k=50':>10}")

for key, values in local_geometry.items():
    print(
        f"{key:<10}"
        + "".join(
            f"{values[str(k)]['mean']:>10.4f}"
            for k in NEIGHBOURHOODS
        )
    )

print("\nPAIRED NEIGHBOURHOOD EFFECTS")

for k, comparisons in neighbourhood_effects.items():
    for key, stats in comparisons.items():
        lo, hi = stats["bootstrap_mean_ci95"]
        print(
            f"k={k:<3} {key:<35} "
            f"{stats['mean']:+.6f} "
            f"[{lo:+.6f}, {hi:+.6f}]"
        )

print("\nJOINT SOURCE AND FULL-TEXT OUTCOMES")

for key, count in quadrants.items():
    print(
        f"{key:<30} {count:>4} "
        f"({count/n:.2%})"
    )

print("\nTOKENIZER LENGTH DIFFERENCE")

print(json.dumps(
    summary["nomic_C_minus_D_tokens"],
    indent=2,
))

print("\nEXPLORATORY CORRELATIONS")

for key, rho in correlations.items():
    value = (
        f"{rho:+.6f}"
        if rho is not None else "undefined"
    )
    print(f"{key:<55} {value}")

print("\nOutput:", OUTPUT)
