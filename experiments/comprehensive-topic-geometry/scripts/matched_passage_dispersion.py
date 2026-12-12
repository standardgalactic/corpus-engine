#!/usr/bin/env python3

import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]

RUN = (
    BASE / "embeddings/comprehensive-fulltext-geometry-v1"
    / "a57dfb4a3a984491/full"
)

META = RUN / "corrected-metadata-v1"
OUT = RUN / "matched-passage-dispersion-v1"

OUT.mkdir(parents=True, exist_ok=True)

BUDGETS = (5, 10, 20, 50, 100)
REPLICATES = 200
SEED = 42

index_path = META / "manuscript-index.json"
matrix_path = RUN / "manuscript-embeddings.npz"

manifest = json.loads(
    (META / "migration-manifest.json").read_text()
)

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()

assert sha256(matrix_path) == (
    manifest["original_matrix_sha256"]
)

assert sha256(index_path) == (
    manifest["corrected_index_sha256"]
)

records = [
    r for r in json.loads(index_path.read_text())
    if r["source_status"] == "fulltext_candidate"
]

with np.load(matrix_path, allow_pickle=False) as data:
    passages = data["chunks"]

def describe(values):

    values = np.asarray(values, dtype=float)

    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "median": float(np.median(values)),
        "q05": float(np.quantile(values, .05)),
        "q95": float(np.quantile(values, .95)),
    }

def correlation(x, y):

    rho, p = spearmanr(x, y)

    return {
        "rho": float(rho) if np.isfinite(rho) else None,
        "unadjusted_pvalue":
            float(p) if np.isfinite(p) else None,
    }

results = []

for i, r in enumerate(records):

    start = r["chunk_start"]
    end = r["chunk_end"]

    P = passages[start:end].astype(np.float64)
    n = len(P)

    assert n == r["chunk_count"]
    assert np.isfinite(P).all()

    assert np.allclose(
        np.linalg.norm(P, axis=1),
        1,
        atol=1e-5
    )

    full_dispersion = float(
        1 - np.linalg.norm(P.mean(axis=0))
    )

    result = {
        "manuscript_id": r["manuscript_id"],
        "title": r.get("display_title", r["title"]),
        "date": r.get("date"),
        "representation": r["representation"],
        "source_tokens": r["source_tokens"],
        "chunks": n,
        "full_dispersion": full_dispersion,
        "matched_dispersion": {},
    }

    for k in BUDGETS:

        if n < k:
            continue

        seed_material = (
            f'{SEED}:{r["manuscript_id"]}:{k}'
        ).encode()

        seed = int.from_bytes(
            hashlib.sha256(seed_material).digest()[:8],
            "little"
        )

        rng = np.random.default_rng(seed)

        if n == k:

            samples = np.full(
                REPLICATES, full_dispersion
            )

        else:

            indices = np.stack([
                rng.choice(n, k, replace=False)
                for _ in range(REPLICATES)
            ])

            centroids = P[indices].mean(axis=1)

            samples = 1 - np.linalg.norm(
                centroids, axis=1
            )

        result["matched_dispersion"][str(k)] = {
            "mean": float(samples.mean()),
            "std": float(samples.std()),
            "q05": float(np.quantile(samples, .05)),
            "q95": float(np.quantile(samples, .95)),
        }

    results.append(result)

    if (i + 1) % 100 == 0:
        print(f"Processed {i+1}/{len(records)}")

summary = {
    "version": "matched-passage-dispersion-v1",
    "seed": SEED,
    "replicates": REPLICATES,
    "budgets": list(BUDGETS),
    "matrix_sha256": manifest["original_matrix_sha256"],
    "index_sha256": manifest["corrected_index_sha256"],
    "by_budget": {},
}

for k in BUDGETS:

    eligible = [
        r for r in results
        if str(k) in r["matched_dispersion"]
    ]

    if not eligible:
        continue

    full = [
        r["full_dispersion"] for r in eligible
    ]

    matched = [
        r["matched_dispersion"][str(k)]["mean"]
        for r in eligible
    ]

    lengths = np.log([
        r["source_tokens"] for r in eligible
    ])

    summary["by_budget"][str(k)] = {
        "eligible_manuscripts": len(eligible),
        "full_dispersion": describe(full),
        "matched_dispersion": describe(matched),
        "full_vs_matched_rank_correlation":
            correlation(full, matched),
        "length_vs_full_dispersion":
            correlation(lengths, full),
        "length_vs_matched_dispersion":
            correlation(lengths, matched),
    }

def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

write_json(OUT / "manuscripts.json", results)
write_json(OUT / "summary.json", summary)

print(json.dumps(summary, indent=2))

eligible = [
    r for r in results
    if "20" in r["matched_dispersion"]
]

ranked = sorted(
    eligible,
    key=lambda r:
        r["matched_dispersion"]["20"]["mean"],
    reverse=True
)

print("\nHighest matched dispersion (20 passages):")

for r in ranked[:20]:

    print(
        f'{r["matched_dispersion"]["20"]["mean"]:.6f}',
        f'{r["full_dispersion"]:.6f}',
        f'{r["chunks"]:5d}',
        r["title"]
    )

print("\nLowest matched dispersion (20 passages):")

for r in reversed(ranked[-20:]):

    print(
        f'{r["matched_dispersion"]["20"]["mean"]:.6f}',
        f'{r["full_dispersion"]:.6f}',
        f'{r["chunks"]:5d}',
        r["title"]
    )

print("\nResults:", OUT)
