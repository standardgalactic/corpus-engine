"""Positional distribution of representational value."""

import csv
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from corpus_configuration import inventory_directory


VERSION = "positional-geometry-v1"

ROOT = inventory_directory()

RUN = (
    ROOT / "representations"
    / "fulltext-embeddings-v1"
    / "f6d931bbdce6e6a0"
)

OUTPUT = ROOT / "comparative-analysis" / VERSION
OUTPUT.mkdir(parents=True, exist_ok=True)

LENGTHS = (1, 2, 4, 8, 16)
POSITIONS = np.linspace(0, 1, 11)

SECTIONS = (
    "introduction",
    "body",
    "conclusion",
)

METRICS = (
    "inclusive",
    "complementary",
    "inclusion_gap",
)

BOOTSTRAPS = 10000
SEED = 42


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

    if len(delta) == 0:
        return None

    rng = np.random.default_rng(SEED)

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


def correlation(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    if len(a) < 3:
        return None

    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None

    value = spearmanr(a, b).statistic

    return (
        float(value)
        if np.isfinite(value)
        else None
    )


manifest = read_json(
    RUN / "run-manifest.json"
)

index = read_json(
    RUN / "full/document-index.json"
)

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

assert sum(
    r["chunk_count"] for r in index
) == 12511


def unique_window_tokens(chunks):
    """Count the union of source-token intervals.

    Token coordinates are local to each section.
    """

    intervals = defaultdict(list)

    for chunk in chunks:
        intervals[chunk["section"]].append((
            chunk["token_start"],
            chunk["token_end"],
        ))

    total = 0

    for section_intervals in intervals.values():
        section_intervals.sort()

        start, end = section_intervals[0]

        for a, b in section_intervals[1:]:
            if a <= end:
                end = max(end, b)
            else:
                total += end - start
                start, end = a, b

        total += end - start

    return total


def window_section(chunks):
    sections = {
        chunk["section"]
        for chunk in chunks
    }

    if len(sections) == 1:
        return next(iter(sections))

    return "mixed"


def evaluate_document(record):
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

    assert file_hash(path) == record["vectors_sha256"]

    with np.load(path, allow_pickle=False) as data:
        vectors = data["chunks"].astype(
            np.float64
        )

        stored_mean = data[
            "normalized_mean"
        ].astype(np.float64)

    chunks = record["chunks"]
    n = len(chunks)

    assert vectors.shape == (n, 768)
    assert np.isfinite(vectors).all()

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1,
        atol=1e-5,
    )

    # Verify the extracted section ordering.

    section_order = [
        SECTIONS.index(c["section"])
        for c in chunks
    ]

    assert section_order == sorted(section_order)

    # Verify that no non-adjacent chunks share
    # source-token intervals within a section.

    for i in range(n):
        for j in range(i + 2, n):
            if (
                chunks[i]["section"]
                != chunks[j]["section"]
            ):
                continue

            assert (
                chunks[i]["token_end"]
                <= chunks[j]["token_start"]
            ), (doc, i, j)

    # Prefix sums permit efficient window pooling.

    prefix = np.vstack([
        np.zeros((1, 768)),
        np.cumsum(vectors, axis=0),
    ])

    total = prefix[-1]
    full = normalize(total)

    assert np.allclose(
        full, stored_mean,
        atol=1e-5,
    )

    document_tokens = unique_window_tokens(
        chunks
    )

    rows = []

    for length in LENGTHS:

        # Require at least one complementary
        # chunk after excluding both neighbours.

        if n < length + 3:
            continue

        for start in range(n - length + 1):
            end = start + length

            window = normalize(
                prefix[end] - prefix[start]
            )

            # Exclude the window and immediate
            # neighbouring chunks.

            guard_start = max(0, start - 1)
            guard_end = min(n, end + 1)

            remaining = (
                n - (guard_end - guard_start)
            )

            if remaining <= 0:
                continue

            complement = normalize(
                total
                - (
                    prefix[guard_end]
                    - prefix[guard_start]
                )
            )

            selected = chunks[start:end]

            retained_tokens = unique_window_tokens(
                selected
            )

            inclusive = cosine(window, full)

            complementary = cosine(
                window, complement
            )

            rows.append({
                "document_id": doc,
                "document_chunks": n,
                "document_tokens": document_tokens,
                "window_chunks": length,
                "start_chunk": start,
                "end_chunk": end,
                "relative_position": (
                    start / (n - length)
                ),
                "section": window_section(
                    selected
                ),
                "retained_tokens": retained_tokens,
                "retained_fraction": (
                    retained_tokens
                    / document_tokens
                ),
                "complement_chunks": remaining,
                "inclusive": inclusive,
                "complementary": complementary,
                "inclusion_gap": (
                    inclusive - complementary
                ),
            })

    return rows


all_windows = []
by_document = defaultdict(list)

print("\nEXHAUSTIVE POSITIONAL EVALUATION")
print("=" * 78)

for i, record in enumerate(index, 1):
    rows = evaluate_document(record)

    all_windows.extend(rows)

    for row in rows:
        by_document[
            row["document_id"],
            row["window_chunks"],
        ].append(row)

    if i % 50 == 0 or i == len(index):
        print(
            f"{i}/{len(index)} manuscripts | "
            f"{len(all_windows)} windows",
            flush=True,
        )


# Save every evaluated window for later
# chronological and research-programme analysis.

window_path = OUTPUT / "window-results.csv"

with window_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(all_windows[0]),
    )

    writer.writeheader()
    writer.writerows(all_windows)


# Each manuscript contributes one observation
# per window length and sampled position.

profiles = []

for (doc, length), rows in sorted(
    by_document.items()
):
    rows.sort(
        key=lambda r: r["start_chunk"]
    )

    random_baseline = {
        metric: float(np.mean([
            r[metric] for r in rows
        ]))
        for metric in METRICS
    }

    for position in POSITIONS:
        # Select the available start position
        # closest to the target position.

        row = min(
            rows,
            key=lambda r: abs(
                r["relative_position"] - position
            ),
        )

        profiles.append({
            **row,
            "target_position": float(position),
            "random_window_baseline": (
                random_baseline
            ),
            "complementary_above_random": (
                row["complementary"]
                - random_baseline["complementary"]
            ),
        })

write_json(
    "document-position-profiles.json",
    profiles,
)


# Position profiles on all available documents.

position_summary = {}

print("\nPOSITIONAL PROFILES")
print("=" * 78)

for length in LENGTHS:
    rows = [
        r for r in profiles
        if r["window_chunks"] == length
    ]

    position_summary[str(length)] = {}

    print(f"\nWindow length: {length} chunks")

    for position in POSITIONS:
        subset = [
            r for r in rows
            if r["target_position"] == position
        ]

        if not subset:
            continue

        result = {
            metric: describe([
                r[metric] for r in subset
            ])
            for metric in METRICS
        }

        result["above_random"] = describe([
            r["complementary_above_random"]
            for r in subset
        ])

        result["retained_tokens"] = describe([
            r["retained_tokens"]
            for r in subset
        ])

        result["retained_fraction"] = describe([
            r["retained_fraction"]
            for r in subset
        ])

        result["actual_position"] = describe([
            r["relative_position"]
            for r in subset
        ])

        key = f"{position:.1f}"

        position_summary[
            str(length)
        ][key] = result

        print(
            f"position={position:>4.1f} "
            f"n={len(subset):>3} "
            f"inclusive="
            f"{result['inclusive']['mean']:.6f} "
            f"complement="
            f"{result['complementary']['mean']:.6f} "
            f"above_random="
            f"{result['above_random']['mean']:+.6f}"
        )

write_json(
    "position-summary.json",
    position_summary,
)


# Compare first and last windows on the
# same documents and at identical chunk counts.

endpoint_results = {}

print("\nPAIRED ENDPOINT COMPARISONS")
print("=" * 78)

for length in LENGTHS:
    pairs = [
        (doc, rows[0], rows[-1])
        for (doc, size), rows
        in by_document.items()
        if size == length
    ]

    if not pairs:
        continue

    result = {
        "documents": len(pairs),
        "document_ids": [
            doc for doc, _, _ in pairs
        ],
    }

    for metric in METRICS:
        result[metric] = paired_effect(
            [last[metric] for _, _, last in pairs],
            [first[metric] for _, first, _ in pairs],
        )

    result["retained_token_difference"] = describe([
        last["retained_tokens"]
        - first["retained_tokens"]
        for _, first, last in pairs
    ])

    result["token_difference_vs_effect"] = (
        correlation(
            [
                last["retained_tokens"]
                - first["retained_tokens"]
                for _, first, last in pairs
            ],
            [
                last["complementary"]
                - first["complementary"]
                for _, first, last in pairs
            ],
        )
    )

    endpoint_results[str(length)] = result

    effect = result["complementary"]

    print(
        f"length={length:<3} "
        f"n={len(pairs):>3} "
        f"last-first="
        f"{effect['mean']:+.6f} "
        f"positive="
        f"{effect['positive_fraction']:.2%}"
    )

write_json(
    "endpoint-comparisons.json",
    endpoint_results,
)


# Section-specific comparisons.
#
# Average all eligible windows within each
# section before making paired comparisons.

section_profiles = {}

for (doc, length), rows in by_document.items():
    groups = defaultdict(list)

    for row in rows:
        if row["section"] != "mixed":
            groups[row["section"]].append(row)

    section_profiles[doc, length] = {
        section: {
            **{
                metric: float(np.mean([
                    r[metric] for r in values
                ]))
                for metric in METRICS
            },
            "retained_tokens": float(np.mean([
                r["retained_tokens"]
                for r in values
            ])),
            "windows": len(values),
        }
        for section, values in groups.items()
    }


section_results = {}

print("\nMATCHED SECTION COMPARISONS")
print("=" * 78)

for length in LENGTHS:
    section_results[str(length)] = {}

    for a, b in (
        ("conclusion", "introduction"),
        ("conclusion", "body"),
        ("introduction", "body"),
    ):
        pairs = [
            (doc, values[a], values[b])
            for (doc, size), values
            in section_profiles.items()
            if size == length
            and a in values
            and b in values
        ]

        if not pairs:
            continue

        result = {
            "documents": len(pairs),
            "document_ids": [
                doc for doc, _, _ in pairs
            ],
            **{
                metric: paired_effect(
                    [x[metric] for _, x, _ in pairs],
                    [y[metric] for _, _, y in pairs],
                )
                for metric in METRICS
            },
            "retained_token_difference": describe([
                x["retained_tokens"]
                - y["retained_tokens"]
                for _, x, y in pairs
            ]),
        }

        key = f"{a}-{b}"

        section_results[
            str(length)
        ][key] = result

        effect = result["complementary"]

        print(
            f"length={length:<3} "
            f"{key:<27} "
            f"n={len(pairs):>3} "
            f"delta={effect['mean']:+.6f} "
            f"positive="
            f"{effect['positive_fraction']:.2%}"
        )

write_json(
    "section-comparisons.json",
    section_results,
)


# Length analysis on a fixed population.

fixed_population = set(population)

for length in LENGTHS:
    fixed_population &= {
        doc for doc, size in by_document
        if size == length
    }

fixed_population = sorted(fixed_population)

length_results = {}

print("\nFIXED-POPULATION LENGTH SCALING")
print("=" * 78)

print(
    "Common manuscripts:",
    len(fixed_population),
)

for length in LENGTHS:
    if not fixed_population:
        break

    values = []

    for doc in fixed_population:
        rows = by_document[doc, length]

        values.append({
            metric: float(np.mean([
                r[metric] for r in rows
            ]))
            for metric in METRICS
        })

    result = {
        metric: describe([
            r[metric] for r in values
        ])
        for metric in METRICS
    }

    length_results[str(length)] = result

    print(
        f"length={length:<3} "
        f"inclusive="
        f"{result['inclusive']['mean']:.6f} "
        f"complement="
        f"{result['complementary']['mean']:.6f} "
        f"gap="
        f"{result['inclusion_gap']['mean']:.6f}"
    )

write_json(
    "fixed-population-length-scaling.json",
    {
        "document_ids": fixed_population,
        "results": length_results,
    },
)


# Within-document positional correlations.

position_correlations = []

for (doc, length), rows in by_document.items():
    rho = correlation(
        [
            r["relative_position"]
            for r in rows
        ],
        [
            r["complementary"]
            for r in rows
        ],
    )

    position_correlations.append({
        "document_id": doc,
        "window_chunks": length,
        "windows": len(rows),
        "position_spearman": rho,
    })

write_json(
    "document-position-correlations.json",
    position_correlations,
)

correlation_summary = {}

print("\nWITHIN-DOCUMENT POSITIONAL TRENDS")
print("=" * 78)

for length in LENGTHS:
    values = [
        r["position_spearman"]
        for r in position_correlations
        if r["window_chunks"] == length
        and r["position_spearman"] is not None
    ]

    if not values:
        continue

    result = {
        **describe(values),
        "positive_fraction": float(
            np.mean(np.asarray(values) > 0)
        ),
    }

    correlation_summary[str(length)] = result

    print(
        f"length={length:<3} "
        f"n={len(values):>3} "
        f"mean_rho={result['mean']:+.6f} "
        f"positive="
        f"{result['positive_fraction']:.2%}"
    )


summary = {
    "version": VERSION,
    "analysis_status": "exploratory",
    "confirmatory_population_frozen": False,
    "population_size": len(population),
    "fulltext_chunks": 12511,
    "evaluated_windows": len(all_windows),
    "window_lengths": list(LENGTHS),
    "target_positions": POSITIONS.tolist(),
    "reference_run_identity": (
        manifest["run_identity"]
    ),
    "analysis_code_sha256": file_hash(
        Path(__file__)
    ),
    "document_index_sha256": file_hash(
        RUN / "full/document-index.json"
    ),
    "population_sha256": file_hash(
        population_path
    ),
    "fixed_length_population": len(
        fixed_population
    ),
    "position_correlations": (
        correlation_summary
    ),
    "bootstrap_replicates": BOOTSTRAPS,
    "bootstrap_seed": SEED,
    "limitations": [
        "Single-author interconnected corpus.",
        "Chunk counts do not guarantee exact token matching.",
        "Positions refer to extracted chunk order.",
        "Complementary references vary between windows.",
        "Adjacent chunks excluded from complement.",
        "Overlapping windows are not independent.",
        "Each manuscript receives equal aggregate weight.",
        "Bootstrap intervals are descriptive.",
        "Geometric agreement is not semantic adequacy.",
    ],
}

write_json(
    "analysis-summary.json",
    summary,
)

print("\nCOMPLETE")
print("=" * 78)
print("Evaluated windows:", len(all_windows))
print("Output:", OUTPUT)
