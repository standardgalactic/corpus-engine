"""Evaluate source identification under representational compression."""

import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from corpus_configuration import inventory_directory


VERSION = "discriminative-sufficiency-v1"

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
    "A", "B", "C", "D", "E", "F",
    "G", "H", "I", "I2",
    "J1", "J2", "K", "L",
)

GEOMETRIES = (
    "original",
    "corpus_centred",
)

SEEDS = {42, 137, 271, 577, 997}

CONTRASTS = (
    ("C", "D"),
    ("E", "J1"),
    ("F", "J1"),
    ("I", "I2"),
    ("I", "J2"),
    ("J2", "J1"),
    ("K", "B"),
    ("H", "G"),
    ("B", "C"),
    ("B", "D"),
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
    "relational_spearman",
    "neighbour_overlap_10",
    "neighbour_overlap_20",
    "neighbour_overlap_50",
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


# Verify provenance and population alignment.

text_manifest = read_json(
    TEXTUAL / "run-manifest.json"
)

full_manifest = read_json(
    FULLTEXT / "run-manifest.json"
)

population_path = ROOT / "selected-manuscripts.json"

population_hash = file_hash(population_path)

assert (
    text_manifest["population_sha256"]
    == full_manifest["population_sha256"]
    == population_hash
)

for field in (
    "embedding",
    "tokenizer_sha256",
    "chunk_size",
    "overlap",
):
    assert (
        text_manifest[field]
        == full_manifest[field]
    ), field

population = {
    r["document_id"]: r
    for r in read_json(population_path)
}

text_index_path = (
    TEXTUAL / "full/representation-index.json"
)

full_index_path = (
    FULLTEXT / "full/document-index.json"
)

text_index = read_json(text_index_path)
full_index = read_json(full_index_path)

text_matrix_path = (
    TEXTUAL / "full/representation-embeddings.npz"
)

full_matrix_path = (
    FULLTEXT / "full/document-embeddings.npz"
)

with np.load(
    text_matrix_path, allow_pickle=False
) as data:
    text_vectors = data[
        "normalized_mean"
    ].astype(np.float64)

with np.load(
    full_matrix_path, allow_pickle=False
) as data:
    full_vectors = data[
        "normalized_mean"
    ].astype(np.float64)

assert len(population) == 456

assert text_vectors.shape == (8479, 768)
assert full_vectors.shape == (456, 768)

assert len(text_index) == len(text_vectors)
assert len(full_index) == len(full_vectors)

assert {
    r["document_id"] for r in full_index
} == set(population)

assert sorted(
    r["matrix_row"] for r in text_index
) == list(range(len(text_vectors)))

for matrix in (text_vectors, full_vectors):
    assert np.isfinite(matrix).all()

    assert np.allclose(
        np.linalg.norm(matrix, axis=1),
        1.0,
        atol=1e-5,
    )


document_ids = [
    r["document_id"] for r in full_index
]

reference_lookup = {
    doc: i
    for i, doc in enumerate(document_ids)
}

assert len(reference_lookup) == 456

assert len({
    r["leakage_group_id"]
    for r in full_index
}) == 456

titles = {
    doc: population[doc]["title"]
    for doc in document_ids
}


# Construct a unified query population.

queries = []
seen = set()

for record in text_index:
    doc = record["document_id"]
    condition = record["condition"]
    seed = record.get("random_seed")

    assert doc in reference_lookup
    assert condition in CONDITIONS
    assert condition != "L"

    assert (
        record["leakage_group_id"]
        == population[doc]["leakage_group_id"]
    )

    if condition in ("J1", "J2"):
        assert seed in SEEDS
    else:
        assert seed is None

    key = (doc, condition, seed)

    assert key not in seen
    seen.add(key)

    queries.append({
        "document_id": doc,
        "condition": condition,
        "random_seed": seed,
        "matrix_row": record["matrix_row"],
        "source_token_count": (
            record["source_token_count"]
        ),
        "vector_source": "textual",
    })

for i, doc in enumerate(document_ids):
    queries.append({
        "document_id": doc,
        "condition": "L",
        "random_seed": None,
        "matrix_row": i,
        "source_token_count": None,
        "vector_source": "fulltext",
    })

assert len(queries) == 8935

query_vectors = np.stack([
    (
        text_vectors[q["matrix_row"]]
        if q["vector_source"] == "textual"
        else full_vectors[q["matrix_row"]]
    )
    for q in queries
])


# Corpus centring uses a common transformation
# for all queries and all references.

background = full_vectors.mean(axis=0)

geometry_data = {
    "original": (
        query_vectors,
        full_vectors,
    ),
    "corpus_centred": (
        normalize(query_vectors - background),
        normalize(full_vectors - background),
    ),
}


def evaluate_query(
    query, scores, reference_scores,
    geometry,
):
    doc = query["document_id"]
    source = reference_lookup[doc]

    source_score = float(scores[source])

    competitors = scores.copy()
    competitors[source] = -np.inf

    competitor = int(np.argmax(competitors))
    competitor_score = float(
        competitors[competitor]
    )

    # Conservative treatment of exact score ties.

    rank = 1 + int(np.sum(
        competitors >= source_score
    ))

    reference_neighbours = (
        reference_scores.copy()
    )

    reference_neighbours[source] = -np.inf

    hard_order = np.argsort(
        -reference_neighbours,
        kind="stable",
    )

    hard_negatives = hard_order[:10]

    hard_scores = scores[hard_negatives]

    query_order = np.argsort(
        -competitors,
        kind="stable",
    )

    mask = np.ones(
        len(scores), dtype=bool
    )

    mask[source] = False

    rho = spearmanr(
        scores[mask],
        reference_scores[mask],
    ).statistic

    if not np.isfinite(rho):
        raise ValueError(
            "Undefined relational correlation"
        )

    result = {
        **query,
        "geometry": geometry,
        "title": titles[doc],
        "source_cosine": source_score,
        "competitor_document_id": (
            document_ids[competitor]
        ),
        "competitor_title": titles[
            document_ids[competitor]
        ],
        "competitor_cosine": competitor_score,
        "margin": (
            source_score - competitor_score
        ),
        "rank": rank,
        "reciprocal_rank": 1.0 / rank,
        "top1": int(rank == 1),
        "top5": int(rank <= 5),
        "top10": int(rank <= 10),
        "hard_negative_accuracy": float(
            np.mean(source_score > hard_scores)
        ),
        "hard_negative_margin": (
            source_score
            - float(hard_scores.max())
        ),
        "relational_spearman": float(rho),
    }

    for k in (10, 20, 50):
        overlap = len(
            set(query_order[:k])
            & set(hard_order[:k])
        ) / k

        result[
            f"neighbour_overlap_{k}"
        ] = overlap

    return result


rows = []

print("\nDISCRIMINATIVE REPRESENTATIONAL SUFFICIENCY")
print("=" * 78)

with threadpool_limits(limits=2):
    for geometry, (
        query_matrix, reference_matrix
    ) in geometry_data.items():

        similarities = np.clip(
            query_matrix @ reference_matrix.T,
            -1.0, 1.0,
        )

        reference_similarities = np.clip(
            reference_matrix @ reference_matrix.T,
            -1.0, 1.0,
        )

        for i, query in enumerate(queries):
            source = reference_lookup[
                query["document_id"]
            ]

            rows.append(
                evaluate_query(
                    query,
                    similarities[i],
                    reference_similarities[source],
                    geometry,
                )
            )

        print(
            f"{geometry}: "
            f"{len(queries)} queries",
            flush=True,
        )

assert len(rows) == 17870

with (
    OUTPUT / "retrieval-results.csv"
).open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


# Aggregate random excerpts within manuscripts.
# Strict availability requires all five seeds.

grouped = defaultdict(list)

for row in rows:
    grouped[
        row["geometry"],
        row["condition"],
        row["document_id"],
    ].append(row)

document_results = {}

for key, values in grouped.items():
    geometry, condition, doc = key

    if condition in ("J1", "J2"):
        if {
            r["random_seed"] for r in values
        } != SEEDS:
            continue
    else:
        assert len(values) == 1

    document_results[key] = {
        metric: float(np.mean([
            r[metric] for r in values
        ]))
        for metric in METRICS
    }

write_json(
    "document-retrieval-results.json",
    [
        {
            "geometry": geometry,
            "condition": condition,
            "document_id": doc,
            **result,
        }
        for (
            geometry, condition, doc
        ), result in document_results.items()
    ],
)


def available(geometry, condition):
    return {
        doc
        for g, c, doc in document_results
        if g == geometry and c == condition
    }


def metric_values(
    geometry, condition, docs, metric
):
    return np.array([
        document_results[
            geometry, condition, doc
        ][metric]
        for doc in docs
    ])


# Main retrieval tables.

summary = {}

print("\nRETRIEVAL PERFORMANCE")
print("=" * 78)

for geometry in GEOMETRIES:
    summary[geometry] = {}

    print(f"\n{geometry.upper()}")

    print(
        f"{'Cond':<6}"
        f"{'N':>5}"
        f"{'Top1':>10}"
        f"{'Top5':>10}"
        f"{'MRR':>10}"
        f"{'Margin':>12}"
        f"{'Cosine':>12}"
    )

    for condition in CONDITIONS:
        docs = sorted(
            available(geometry, condition)
        )

        if not docs:
            continue

        result = {
            metric: describe(
                metric_values(
                    geometry, condition,
                    docs, metric,
                )
            )
            for metric in METRICS
        }

        summary[geometry][condition] = result

        print(
            f"{condition:<6}"
            f"{len(docs):>5}"
            f"{result['top1']['mean']:>10.2%}"
            f"{result['top5']['mean']:>10.2%}"
            f"{result['reciprocal_rank']['mean']:>10.6f}"
            f"{result['margin']['mean']:>+12.6f}"
            f"{result['source_cosine']['mean']:>12.6f}"
        )

write_json(
    "retrieval-summary.json",
    summary,
)


# Hard-negative discrimination.

print("\nHARD-NEGATIVE DISCRIMINATION")
print("=" * 78)

for geometry in GEOMETRIES:
    print(f"\n{geometry.upper()}")

    for condition in CONDITIONS:
        result = summary[geometry][condition]

        print(
            f"{condition:<6}"
            f"accuracy="
            f"{result['hard_negative_accuracy']['mean']:>9.2%} "
            f"margin="
            f"{result['hard_negative_margin']['mean']:>+10.6f} "
            f"rho="
            f"{result['relational_spearman']['mean']:.6f}"
        )


# Paired contrasts on identical manuscripts.

contrasts = {}

print("\nPAIRED RETRIEVAL CONTRASTS")
print("=" * 78)

for geometry in GEOMETRIES:
    contrasts[geometry] = {}

    print(f"\n{geometry.upper()}")

    for a, b in CONTRASTS:
        docs = sorted(
            available(geometry, a)
            & available(geometry, b)
        )

        if not docs:
            continue

        result = {
            "documents": len(docs),
            "document_ids": docs,
            "effects": {
                metric: paired_effect(
                    metric_values(
                        geometry, a, docs, metric
                    ),
                    metric_values(
                        geometry, b, docs, metric
                    ),
                )
                for metric in METRICS
            },
        }

        contrasts[geometry][f"{a}-{b}"] = result

        effects = result["effects"]

        print(
            f"{a+'-'+b:<9}"
            f"n={len(docs):>3} "
            f"Top1="
            f"{effects['top1']['mean']:>+9.2%} "
            f"MRR="
            f"{effects['reciprocal_rank']['mean']:>+10.6f} "
            f"margin="
            f"{effects['margin']['mean']:>+10.6f}"
        )

write_json(
    "paired-retrieval-contrasts.json",
    contrasts,
)


# Measure the effect of corpus centring.

centring_effects = {}

print("\nEFFECT OF CORPUS CENTRING")
print("=" * 78)

for condition in CONDITIONS:
    docs = sorted(
        available("original", condition)
        & available("corpus_centred", condition)
    )

    result = {
        metric: paired_effect(
            metric_values(
                "corpus_centred",
                condition, docs, metric,
            ),
            metric_values(
                "original",
                condition, docs, metric,
            ),
        )
        for metric in METRICS
    }

    centring_effects[condition] = result

    print(
        f"{condition:<6}"
        f"Top1="
        f"{result['top1']['mean']:>+9.2%} "
        f"MRR="
        f"{result['reciprocal_rank']['mean']:>+10.6f} "
        f"margin="
        f"{result['margin']['mean']:>+10.6f}"
    )

write_json(
    "centring-effects.json",
    centring_effects,
)


# Preserve the directed confusion network.
# Each edge records a failed source identification.

confusions = defaultdict(list)

for row in rows:
    if row["top1"]:
        continue

    key = (
        row["geometry"],
        row["condition"],
        row["document_id"],
        row["competitor_document_id"],
    )

    confusions[key].append(row)

edges = []

for (
    geometry, condition, source, target
), values in confusions.items():

    edges.append({
        "geometry": geometry,
        "condition": condition,
        "source_document_id": source,
        "source_title": titles[source],
        "competitor_document_id": target,
        "competitor_title": titles[target],
        "observations": len(values),
        "mean_margin": float(np.mean([
            r["margin"] for r in values
        ])),
        "mean_source_rank": float(np.mean([
            r["rank"] for r in values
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


# High resemblance but unsuccessful identification.

resemblance_failures = {}

print("\nHIGH-RESEMBLANCE RETRIEVAL FAILURES")
print("=" * 78)

for condition in CONDITIONS:
    subset = [
        r for r in rows
        if r["geometry"] == "original"
        and r["condition"] == condition
    ]

    high = [
        r for r in subset
        if r["source_cosine"] >= 0.95
    ]

    failed = [
        r for r in high
        if not r["top1"]
    ]

    result = {
        "queries": len(subset),
        "high_resemblance_queries": len(high),
        "high_resemblance_failures": len(failed),
        "conditional_failure_rate": (
            len(failed) / len(high)
            if high else None
        ),
    }

    resemblance_failures[condition] = result

    rate = result["conditional_failure_rate"]

    rate_string = (
        f"{rate:.2%}"
        if rate is not None else "undefined"
    )

    print(
        f"{condition:<6}"
        f"high={len(high):>5} "
        f"failed={len(failed):>5} "
        f"failure_rate={rate_string}"
    )

write_json(
    "high-resemblance-failures.json",
    resemblance_failures,
)


# Record the most severe confusion examples.

examples = sorted(
    [
        r for r in rows
        if r["geometry"] == "original"
        and r["source_cosine"] >= 0.95
        and not r["top1"]
    ],
    key=lambda r: r["margin"],
)[:50]

write_json(
    "high-resemblance-confusion-examples.json",
    examples,
)


# L is a self-retrieval positive control.

for geometry in GEOMETRIES:
    result = summary[geometry]["L"]

    if result["top1"]["mean"] != 1.0:
        print(
            "WARNING: fulltext self-retrieval "
            f"is imperfect in {geometry}. "
            "Inspect duplicate vectors and ties."
        )


audit = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "reference_population": len(full_vectors),
    "textual_queries": len(text_vectors),
    "fulltext_control_queries": len(full_vectors),
    "queries_per_geometry": len(queries),
    "total_evaluations": len(rows),
    "geometries": list(GEOMETRIES),
    "conditions": list(CONDITIONS),
    "background_mean_norm": float(
        np.linalg.norm(background)
    ),
    "random_excerpt_policy": (
        "Average metrics across all five seeds; "
        "exclude incomplete replicate sets "
        "from manuscript-level summaries."
    ),
    "population_sha256": population_hash,
    "textual_index_sha256": file_hash(
        text_index_path
    ),
    "fulltext_index_sha256": file_hash(
        full_index_path
    ),
    "textual_matrix_sha256": file_hash(
        text_matrix_path
    ),
    "fulltext_matrix_sha256": file_hash(
        full_matrix_path
    ),
    "analysis_code_sha256": file_hash(
        Path(__file__)
    ),
    "bootstrap_replicates": BOOTSTRAPS,
    "limitations": [
        "Single-author interconnected corpus.",
        "Source identification is not semantic adequacy.",
        "Fulltext references may contain query material.",
        "L is a trivial self-retrieval positive control.",
        "Corpus centring uses the reference population.",
        "Hard negatives depend on the evaluation geometry.",
        "Shared embedding model for queries and references.",
        "Related manuscripts may be legitimate alternatives.",
        "Bootstrap intervals are descriptive.",
        "High resemblance threshold of 0.95 is exploratory.",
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
