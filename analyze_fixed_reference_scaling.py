"""Fixed-reference scaling and chunk-selection experiments."""

import csv
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from corpus_configuration import inventory_directory


VERSION = "fixed-reference-scaling-v1"

ROOT = inventory_directory()

RUN = (
    ROOT / "representations"
    / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0"
)

OUTPUT = ROOT / "comparative-analysis" / VERSION
OUTPUT.mkdir(parents=True, exist_ok=True)

LENGTHS = (1, 2, 4, 8, 16)
SEEDS = (42, 137, 271, 577, 997)

POLICIES = (
    "random",
    "contiguous",
    "distributed",
    "boundary",
    "centrality",
    "diversity",
    "coverage",
)

REFERENCE_FRACTION = 0.25
MIN_REFERENCE_CHUNKS = 3
MAX_LENGTH = max(LENGTHS)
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


def normalize(vector):
    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid vector norm")

    return vector / norm


def cosine(a, b):
    return float(np.clip(
        np.dot(a, b), -1, 1
    ))


def describe(values):
    x = np.asarray(values, dtype=np.float64)

    if len(x) == 0:
        return None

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


def paired_effect(a, b):
    delta = (
        np.asarray(a, dtype=np.float64)
        - np.asarray(b, dtype=np.float64)
    )

    assert len(delta) > 0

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


def derived_rng(document_id, seed, purpose):
    material = (
        f"{document_id}:{seed}:{purpose}"
    ).encode()

    digest = hashlib.sha256(material).digest()

    return np.random.default_rng(
        int.from_bytes(digest[:8], "big")
    )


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


def contiguous_starts(candidate, length):
    candidate_set = set(candidate)

    return [
        start for start in candidate
        if all(
            j in candidate_set
            for j in range(start, start + length)
        )
    ]


def feasible_partitions(chunks):
    """Enumerate valid fixed-reference blocks."""

    n = len(chunks)

    reference_length = max(
        MIN_REFERENCE_CHUNKS,
        int(round(n * REFERENCE_FRACTION)),
    )

    if n < reference_length + MAX_LENGTH:
        return []

    partitions = []

    for start in range(
        n - reference_length + 1
    ):
        reference = list(range(
            start,
            start + reference_length,
        ))

        reference_set = set(reference)

        candidate = [
            i for i in range(n)
            if i not in reference_set
            and not any(
                overlaps(chunks[i], chunks[j])
                for j in reference
            )
        ]

        if len(candidate) < MAX_LENGTH:
            continue

        starts = contiguous_starts(
            candidate, MAX_LENGTH
        )

        if not starts:
            continue

        partitions.append({
            "reference": reference,
            "candidate": candidate,
            "contiguous_starts": starts,
        })

    return partitions


def distributed_order(candidate):
    """Nested farthest-position selection."""

    positions = np.asarray(
        candidate, dtype=np.float64
    )

    midpoint = (
        positions[0] + positions[-1]
    ) / 2

    first = int(np.argmin(
        np.abs(positions - midpoint)
    ))

    selected = [first]

    distance = np.abs(
        positions - positions[first]
    )

    while len(selected) < MAX_LENGTH:
        scores = distance.copy()
        scores[selected] = -np.inf

        next_index = int(np.argmax(scores))
        selected.append(next_index)

        distance = np.minimum(
            distance,
            np.abs(
                positions - positions[next_index]
            ),
        )

    return [candidate[i] for i in selected]


def boundary_order(candidate):
    """Alternate between earliest and latest."""

    order = []
    left = 0
    right = len(candidate) - 1

    while len(order) < MAX_LENGTH:
        order.append(candidate[left])
        left += 1

        if len(order) < MAX_LENGTH:
            order.append(candidate[right])
            right -= 1

    return order


def centrality_order(candidate, vectors):
    subset = vectors[candidate]

    centroid = normalize(
        subset.mean(axis=0)
    )

    scores = subset @ centroid

    order = np.argsort(
        -scores, kind="stable"
    )[:MAX_LENGTH]

    return [candidate[i] for i in order]


def diversity_order(candidate, similarity):
    """Farthest-first selection in cosine geometry."""

    first = int(np.argmax(
        similarity.mean(axis=0)
    ))

    selected = [first]

    nearest_similarity = (
        similarity[:, first].copy()
    )

    while len(selected) < MAX_LENGTH:
        scores = nearest_similarity.copy()
        scores[selected] = np.inf

        next_index = int(np.argmin(scores))
        selected.append(next_index)

        nearest_similarity = np.maximum(
            nearest_similarity,
            similarity[:, next_index],
        )

    return [candidate[i] for i in selected]


def coverage_order(candidate, similarity):
    """Greedy facility-location maximization."""

    first = int(np.argmax(
        similarity.mean(axis=0)
    ))

    selected = [first]

    coverage = similarity[:, first].copy()

    while len(selected) < MAX_LENGTH:
        gains = np.maximum(
            similarity - coverage[:, None],
            0.0,
        ).mean(axis=0)

        gains[selected] = -np.inf

        next_index = int(np.argmax(gains))
        selected.append(next_index)

        coverage = np.maximum(
            coverage,
            similarity[:, next_index],
        )

    return [candidate[i] for i in selected]


def selection_orders(
    doc, seed, partition, vectors
):
    candidate = partition["candidate"]

    rng = derived_rng(
        doc, seed, "random-selection"
    )

    random_order = rng.permutation(
        candidate
    )[:MAX_LENGTH].tolist()

    rng = derived_rng(
        doc, seed, "contiguous-selection"
    )

    start = int(rng.choice(
        partition["contiguous_starts"]
    ))

    contiguous_order = list(range(
        start, start + MAX_LENGTH
    ))

    subset = vectors[candidate]

    similarity = np.clip(
        subset @ subset.T, -1, 1
    )

    orders = {
        "random": random_order,
        "contiguous": contiguous_order,
        "distributed": distributed_order(
            candidate
        ),
        "boundary": boundary_order(
            candidate
        ),
        "centrality": centrality_order(
            candidate, vectors
        ),
        "diversity": diversity_order(
            candidate, similarity
        ),
        "coverage": coverage_order(
            candidate, similarity
        ),
    }

    candidate_set = set(candidate)

    for policy, order in orders.items():
        assert len(order) == MAX_LENGTH
        assert len(set(order)) == MAX_LENGTH
        assert set(order) <= candidate_set

    return orders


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

population = {
    r["document_id"]: r
    for r in read_json(population_path)
}

assert len(index) == len(population) == 456

assert {
    r["document_id"] for r in index
} == set(population)


rows = []
partitions_used = []
excluded = []
eligible = []

print("\nFIXED-REFERENCE SELECTION EXPERIMENT")
print("=" * 78)

for number, record in enumerate(index, 1):
    doc = record["document_id"]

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
        vectors = data["chunks"].astype(
            np.float64
        )

    chunks = record["chunks"]
    n = len(chunks)

    assert vectors.shape == (n, 768)
    assert np.isfinite(vectors).all()

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5,
    )

    partitions = feasible_partitions(chunks)

    if not partitions:
        excluded.append({
            "document_id": doc,
            "title": record["title"],
            "chunks": n,
            "reason": "no_feasible_fixed_partition",
        })

        continue

    eligible.append(doc)

    document_tokens = unique_tokens(chunks)

    # Draw reference partitions without replacement
    # where possible. Cycle through shuffled feasible
    # partitions if fewer than five are available.

    partition_rng = derived_rng(
        doc, 42, "reference-partition-order"
    )

    partition_indices = []

    while len(partition_indices) < len(SEEDS):
        partition_indices.extend(
            partition_rng.permutation(
                len(partitions)
            ).tolist()
        )

    for seed, partition_index in zip(
        SEEDS, partition_indices
    ):
        partition = partitions[partition_index]

        reference = partition["reference"]
        candidate = partition["candidate"]

        assert not (
            set(reference) & set(candidate)
        )

        assert not any(
            overlaps(chunks[i], chunks[j])
            for i in candidate
            for j in reference
        )

        reference_vector = normalize(
            vectors[reference].mean(axis=0)
        )

        candidate_vector = normalize(
            vectors[candidate].mean(axis=0)
        )

        candidate_reference = cosine(
            candidate_vector,
            reference_vector,
        )

        reference_tokens = unique_tokens([
            chunks[i] for i in reference
        ])

        candidate_tokens = unique_tokens([
            chunks[i] for i in candidate
        ])

        orders = selection_orders(
            doc, seed, partition, vectors
        )

        partitions_used.append({
            "document_id": doc,
            "seed": seed,
            "partition_index": partition_index,
            "feasible_partitions": len(partitions),
            "reference_indices": reference,
            "candidate_indices": candidate,
            "reference_tokens": reference_tokens,
            "candidate_tokens": candidate_tokens,
            "candidate_reference_agreement": (
                candidate_reference
            ),
            "selection_orders": orders,
        })

        for policy, order in orders.items():
            for length in LENGTHS:
                selected = order[:length]

                selected_vectors = vectors[
                    selected
                ]

                representation = normalize(
                    selected_vectors.mean(axis=0)
                )

                heldout_agreement = cosine(
                    representation,
                    reference_vector,
                )

                candidate_agreement = cosine(
                    representation,
                    candidate_vector,
                )

                selected_chunks = [
                    chunks[i] for i in selected
                ]

                retained_tokens = unique_tokens(
                    selected_chunks
                )

                # Internal redundancy among selected
                # chunks, excluding self-similarity.

                if length > 1:
                    similarity = (
                        selected_vectors
                        @ selected_vectors.T
                    )

                    triangle = np.triu_indices(
                        length, k=1
                    )

                    redundancy = float(
                        similarity[triangle].mean()
                    )
                else:
                    redundancy = None

                section_counts = {
                    section: sum(
                        c["section"] == section
                        for c in selected_chunks
                    )
                    for section in (
                        "introduction",
                        "body",
                        "conclusion",
                    )
                }

                rows.append({
                    "document_id": doc,
                    "seed": seed,
                    "policy": policy,
                    "window_chunks": length,
                    "document_chunks": n,
                    "reference_chunks": len(reference),
                    "candidate_chunks": len(candidate),
                    "retained_tokens": retained_tokens,
                    "retained_document_fraction": (
                        retained_tokens
                        / document_tokens
                    ),
                    "retained_candidate_fraction": (
                        retained_tokens
                        / candidate_tokens
                    ),
                    "heldout_agreement": heldout_agreement,
                    "candidate_agreement": candidate_agreement,
                    "candidate_reference_agreement": (
                        candidate_reference
                    ),
                    "difference_from_candidate_reference": (
                        heldout_agreement
                        - candidate_reference
                    ),
                    "redundancy": redundancy,
                    "introduction_chunks": (
                        section_counts["introduction"]
                    ),
                    "body_chunks": (
                        section_counts["body"]
                    ),
                    "conclusion_chunks": (
                        section_counts["conclusion"]
                    ),
                })

    if number % 50 == 0 or number == len(index):
        print(
            f"{number}/{len(index)} manuscripts | "
            f"eligible={len(eligible)} | "
            f"evaluations={len(rows)}",
            flush=True,
        )


assert eligible, "No eligible manuscripts"

assert len(rows) == (
    len(eligible)
    * len(SEEDS)
    * len(POLICIES)
    * len(LENGTHS)
)

with (
    OUTPUT / "evaluation-results.csv"
).open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)

write_json(
    "reference-partitions.json",
    partitions_used,
)

write_json(
    "excluded-documents.json",
    excluded,
)


# Average repeated partitions within each manuscript.
# Manuscripts, not individual evaluations, receive
# equal aggregate weight.

grouped = defaultdict(list)

for row in rows:
    grouped[
        row["document_id"],
        row["policy"],
        row["window_chunks"],
    ].append(row)


document_results = {}

for key, values in grouped.items():
    assert len(values) == len(SEEDS)

    result = {}

    for metric in (
        "heldout_agreement",
        "candidate_agreement",
        "candidate_reference_agreement",
        "difference_from_candidate_reference",
        "retained_tokens",
        "retained_document_fraction",
        "retained_candidate_fraction",
        "redundancy",
        "introduction_chunks",
        "body_chunks",
        "conclusion_chunks",
    ):
        valid = [
            r[metric] for r in values
            if r[metric] is not None
        ]

        result[metric] = (
            float(np.mean(valid))
            if valid else None
        )

    result["partition_sd"] = float(
        np.std([
            r["heldout_agreement"]
            for r in values
        ], ddof=1)
    )

    document_results[key] = result


write_json(
    "document-results.json",
    [
        {
            "document_id": doc,
            "policy": policy,
            "window_chunks": length,
            **result,
        }
        for (doc, policy, length), result
        in document_results.items()
    ],
)


def values(policy, length, metric):
    return np.array([
        document_results[
            doc, policy, length
        ][metric]
        for doc in eligible
    ], dtype=np.float64)


# Fixed-population scaling profiles.

scaling = {}

print("\nFIXED-REFERENCE SCALING")
print("=" * 78)

print("Common manuscripts:", len(eligible))
print("Excluded manuscripts:", len(excluded))

print(
    f"{'Policy':<16}"
    + "".join(
        f"{str(k)+' chunks':>12}"
        for k in LENGTHS
    )
)

for policy in POLICIES:
    scaling[policy] = {}

    for length in LENGTHS:
        result = {}

        for metric in (
            "heldout_agreement",
            "candidate_agreement",
            "difference_from_candidate_reference",
            "retained_tokens",
            "retained_document_fraction",
            "partition_sd",
        ):
            result[metric] = describe(
                values(policy, length, metric)
            )

        if length > 1:
            result["redundancy"] = describe(
                values(
                    policy, length, "redundancy"
                )
            )

        scaling[policy][str(length)] = result

    print(
        f"{policy:<16}"
        + "".join(
            f"{scaling[policy][str(k)]['heldout_agreement']['mean']:>12.6f}"
            for k in LENGTHS
        )
    )

write_json(
    "scaling-summary.json",
    scaling,
)


# Successive length doublings.

doublings = {}

print("\nMARGINAL GAINS FROM LENGTH DOUBLING")
print("=" * 78)

for policy in POLICIES:
    doublings[policy] = {}

    for short, long in zip(
        LENGTHS[:-1], LENGTHS[1:]
    ):
        effect = paired_effect(
            values(
                policy, long,
                "heldout_agreement",
            ),
            values(
                policy, short,
                "heldout_agreement",
            ),
        )

        doublings[policy][
            f"{short}-{long}"
        ] = effect

    print(
        f"{policy:<16}"
        + "".join(
            f"{r['mean']:>+12.6f}"
            for r in doublings[policy].values()
        )
    )

write_json(
    "length-doubling-effects.json",
    doublings,
)


# Compare every selection policy against random.

random_effects = {}

print("\nSELECTION ADVANTAGE OVER RANDOM")
print("=" * 78)

for policy in POLICIES:
    if policy == "random":
        continue

    random_effects[policy] = {}

    for length in LENGTHS:
        effect = paired_effect(
            values(
                policy, length,
                "heldout_agreement",
            ),
            values(
                "random", length,
                "heldout_agreement",
            ),
        )

        random_effects[policy][
            str(length)
        ] = effect

    print(
        f"{policy:<16}"
        + "".join(
            f"{random_effects[policy][str(k)]['mean']:>+12.6f}"
            for k in LENGTHS
        )
    )

write_json(
    "random-baseline-effects.json",
    random_effects,
)


# All pairwise policy comparisons.

pairwise = {}

for a, b in combinations(POLICIES, 2):
    pairwise[f"{a}-{b}"] = {}

    for length in LENGTHS:
        pairwise[f"{a}-{b}"][
            str(length)
        ] = paired_effect(
            values(a, length, "heldout_agreement"),
            values(b, length, "heldout_agreement"),
        )

write_json(
    "pairwise-policy-effects.json",
    pairwise,
)


# Actual retained source-token counts.

print("\nMEAN RETAINED SOURCE TOKENS")
print("=" * 78)

for policy in POLICIES:
    print(
        f"{policy:<16}"
        + "".join(
            f"{scaling[policy][str(k)]['retained_tokens']['mean']:>12.1f}"
            for k in LENGTHS
        )
    )


print("\nINTERNAL REDUNDANCY")
print("=" * 78)

for policy in POLICIES:
    print(
        f"{policy:<16}"
        + "".join(
            f"{scaling[policy][str(k)]['redundancy']['mean']:>12.6f}"
            for k in LENGTHS if k > 1
        )
    )


# Compare selection efficiency at different budgets.

cross_budget = {}

print("\nCROSS-BUDGET COMPARISONS")
print("=" * 78)

for policy in (
    "distributed",
    "boundary",
    "centrality",
    "diversity",
    "coverage",
):
    cross_budget[policy] = {}

    for short, long in zip(
        LENGTHS[:-1], LENGTHS[1:]
    ):
        effect = paired_effect(
            values(
                policy, short,
                "heldout_agreement",
            ),
            values(
                "random", long,
                "heldout_agreement",
            ),
        )

        cross_budget[policy][
            f"{short}-vs-random-{long}"
        ] = effect

        print(
            f"{policy:<14} "
            f"{short:>2} vs random {long:>2} "
            f"delta={effect['mean']:+.6f} "
            f"positive="
            f"{effect['positive_fraction']:.2%}"
        )

write_json(
    "cross-budget-effects.json",
    cross_budget,
)


summary = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "confirmatory_population_frozen": False,
    "population_size": len(population),
    "eligible_documents": len(eligible),
    "excluded_documents": len(excluded),
    "eligible_document_ids": eligible,
    "evaluations": len(rows),
    "reference_partitions": len(partitions_used),
    "policies": list(POLICIES),
    "retained_chunk_counts": list(LENGTHS),
    "seeds": list(SEEDS),
    "reference_fraction": REFERENCE_FRACTION,
    "minimum_reference_chunks": (
        MIN_REFERENCE_CHUNKS
    ),
    "bootstrap_replicates": BOOTSTRAPS,
    "reference_run_identity": (
        manifest["run_identity"]
    ),
    "analysis_code_sha256": file_hash(
        Path(__file__)
    ),
    "document_index_sha256": file_hash(
        index_path
    ),
    "population_sha256": file_hash(
        population_path
    ),
    "limitations": [
        "Single-author interconnected corpus.",
        "Long-manuscript eligibility restriction.",
        "Reference partitions are contiguous blocks.",
        "Reference placement is constrained by eligibility.",
        "Some reference partitions may repeat.",
        "Chunk counts do not guarantee equal unique tokens.",
        "Selection and evaluation share an embedding model.",
        "Reference vectors are withheld from selection.",
        "Boundary selection is position-based.",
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
print("Eligible manuscripts:", len(eligible))
print("Evaluations:", len(rows))
print("Output:", OUTPUT)
