#!/usr/bin/env python3

import argparse
import json
import sys
import time

from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from corpus_engine.embedding import (
    CachedEmbedder,
    fingerprint,
    normalize,
)

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
    file_sha256,
)

from generate_fulltext_embeddings import (
    MODEL,
    PREFIX,
    CHUNK_SIZE,
    OVERLAP,
    section_chunks,
    save_vectors,
    write_json,
)

VERSION = "comprehensive-fulltext-geometry-v1"

BASE = ROOT / "experiments/comprehensive-topic-geometry"
REGISTRY = BASE / "registry/manuscripts-v3.jsonl"

DIMENSION = 768

CACHE = (
    ROOT
    / "experiments/representational-sufficiency"
    / "inventory-v4/embedding-cache"
    / "fulltext-embeddings-v1"
)

def load_registry():

    with REGISTRY.open(encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    ids = [r["manuscript_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate manuscript identities")

    return records

def read_text(record):

    selected = record["selected"]
    path = Path(selected["text_path"])

    if not path.is_absolute():
        path = ROOT / path

    if file_sha256(path) != selected["text_sha256"]:
        raise RuntimeError(f"Text hash mismatch: {path}")

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise RuntimeError(f"Empty text: {path}")

    return text

def make_chunks(tokenizer, record):

    return list(section_chunks(
        tokenizer,
        read_text(record),
        "fulltext",
    ))

def validate(vectors, count):

    if vectors.shape != (count, DIMENSION):
        raise RuntimeError(
            f"Unexpected shape: {vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise RuntimeError("Nonfinite embeddings")

    if not np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5,
    ):
        raise RuntimeError("Non-normalized embeddings")

def preflight(tokenizer, population):

    results = []
    started = time.monotonic()

    for i, record in enumerate(population, 1):

        chunks = make_chunks(tokenizer, record)

        if not chunks:
            raise RuntimeError("Empty chunk sequence")

        result = {
            "manuscript_id": record["manuscript_id"],
            "title": record["title"],
            "status": record["status"],
            "representation": record["selected"]["representation"],
            "text_sha256": record["selected"]["text_sha256"],
            "words": record["selected"]["words"],
            "source_tokens": chunks[-1]["token_end"],
            "embedding_input_tokens": sum(
                c["embedding_input_tokens"]
                for c in chunks
            ),
            "chunk_count": len(chunks),
        }

        results.append(result)

        if i % 50 == 0 or i == len(population):
            print(
                f"{i}/{len(population)} manuscripts | "
                f"{sum(r['chunk_count'] for r in results):,} chunks",
                flush=True,
            )

    total = sum(r["chunk_count"] for r in results)

    summary = {
        "registry_sha256": file_sha256(REGISTRY),
        "tokenizer_sha256": tokenizer.fingerprint(),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "manuscripts": len(results),
        "source_tokens": sum(
            r["source_tokens"] for r in results
        ),
        "embedding_input_tokens": sum(
            r["embedding_input_tokens"] for r in results
        ),
        "chunks": total,
        "float32_matrix_mib": total * DIMENSION * 4 / 1024**2,
        "elapsed_seconds": time.monotonic() - started,
    }

    write_json(
        BASE / "registry/token-preflight.json",
        results,
    )

    write_json(
        BASE / "registry/token-preflight-summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
    )

    parser.add_argument(
        "--limit",
        type=int,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        raise ValueError("Invalid limit")

    if args.batch_size <= 0:
        raise ValueError("Invalid batch size")

    registry = load_registry()

    population = [
        r for r in registry
        if r["selected"] is not None
    ]

    population.sort(key=lambda r: (
        r["date"] or "9999",
        r["manuscript_id"],
    ))

    print("Registry population:", len(registry))
    print("Available texts:", len(population))
    print("Coverage:", dict(Counter(
        r["status"] for r in registry
    )))

    if not population:
        raise RuntimeError("Empty population")

    tokenizer = GGUFTokenizer(
        resolve_ollama_model(MODEL)
    )

    if args.preflight:
        preflight(tokenizer, population)
        return

    embedder = CachedEmbedder(
        MODEL,
        CACHE,
        prefix=PREFIX,
        batch_size=args.batch_size,
    )

    identity = {
        "version": VERSION,
        "registry_sha256": file_sha256(REGISTRY),
        "embedding": embedder.identity,
        "tokenizer_sha256": tokenizer.fingerprint(),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "dimension": DIMENSION,
        "chunking_policy": "continuous_fulltext",
        "runner_sha256": file_sha256(__file__),
        "chunking_module_sha256": file_sha256(
            ROOT / "generate_fulltext_embeddings.py"
        ),
        "embedding_module_sha256": file_sha256(
            ROOT / "corpus_engine/embedding.py"
        ),
        "tokenization_module_sha256": file_sha256(
            ROOT / "corpus_engine/tokenization.py"
        ),
    }

    run_id = fingerprint(identity)

    output = (
        BASE / "embeddings"
        / VERSION / run_id[:16]
    )

    completed = output / "completed"
    completed.mkdir(parents=True, exist_ok=True)

    write_json(
        output / "run-manifest.json",
        {**identity, "run_identity": run_id},
    )

    if args.limit is not None:
        population = population[:args.limit]

    records = []
    started = time.monotonic()

    for i, manuscript in enumerate(population, 1):

        mid = manuscript["manuscript_id"]
        selected = manuscript["selected"]

        metadata_path = completed / f"{mid}.json"
        vectors_path = completed / f"{mid}.npz"

        cached = False

        if metadata_path.exists() and vectors_path.exists():

            try:

                record = json.loads(
                    metadata_path.read_text()
                )

                cached = (
                    record["run_identity"] == run_id
                    and record["manuscript_id"] == mid
                    and record["text_sha256"]
                    == selected["text_sha256"]
                    and record["vectors_sha256"]
                    == file_sha256(vectors_path)
                )

                if cached:
                    with np.load(
                        vectors_path,
                        allow_pickle=False,
                    ) as data:

                        validate(
                            data["chunks"],
                            record["chunk_count"],
                        )

                        validate(
                            data["normalized_mean"][None, :],
                            1,
                        )

            except (ValueError, OSError, KeyError, RuntimeError):
                cached = False

        if cached:

            records.append(record)

            print(
                f"[{i}/{len(population)}] cached "
                f"{manuscript['title'][:70]}",
                flush=True,
            )

            continue

        before = time.monotonic()

        chunks = make_chunks(tokenizer, manuscript)

        if not chunks:
            raise RuntimeError(f"No chunks: {mid}")

        vectors = embedder.embed([
            c["text"] for c in chunks
        ])

        validate(vectors, len(chunks))

        raw_mean = vectors.mean(axis=0)

        centroid = normalize(raw_mean)

        maximum = normalize(
            vectors.max(axis=0)
        )

        distances = 1.0 - np.clip(
            vectors @ centroid,
            -1.0,
            1.0,
        )

        save_vectors(
            vectors_path,
            {
                "chunks": vectors,
                "normalized_mean": centroid,
                "componentwise_max": maximum,
                "centroid_distances": distances,
            },
        )

        record = {
            "run_identity": run_id,
            "manuscript_id": mid,
            "title": manuscript["title"],
            "date": manuscript["date"],
            "date_basis": manuscript["date_basis"],
            "date_precision": manuscript["date_precision"],
            "artifact_ids": manuscript["artifact_ids"],
            "selected_artifact_id": selected["artifact_id"],
            "source_status": manuscript["status"],
            "representation": selected["representation"],
            "quality_flags": selected["quality_flags"],
            "text_sha256": selected["text_sha256"],
            "text_path": selected["text_path"],
            "words": selected["words"],
            "source_tokens": chunks[-1]["token_end"],
            "chunk_count": len(chunks),
            "embedding_dimension": DIMENSION,
            "mean_resultant_length": float(
                np.linalg.norm(raw_mean)
            ),
            "semantic_dispersion": float(
                distances.mean()
            ),
            "semantic_dispersion_std": float(
                distances.std()
            ),
            "maximum_centroid_distance": float(
                distances.max()
            ),
            "chunks": [
                {
                    k: v for k, v in c.items()
                    if k != "text"
                }
                for c in chunks
            ],
            "vectors_file": vectors_path.name,
            "vectors_sha256": file_sha256(vectors_path),
            "elapsed_seconds": time.monotonic() - before,
        }

        write_json(metadata_path, record)

        records.append(record)

        print(
            f"[{i}/{len(population)}] "
            f"{len(chunks):,} chunks | "
            f"{record['elapsed_seconds']:.1f}s | "
            f"{manuscript['title'][:70]}",
            flush=True,
        )

    destination = output / (
        f"pilot-{args.limit}"
        if args.limit is not None
        else "full"
    )

    destination.mkdir(exist_ok=True)

    means = []
    maxima = []
    all_chunks = []

    offset = 0

    for row, record in enumerate(records):

        path = completed / record["vectors_file"]

        with np.load(path, allow_pickle=False) as data:

            means.append(data["normalized_mean"])
            maxima.append(data["componentwise_max"])
            all_chunks.append(data["chunks"])

        record["matrix_row"] = row
        record["chunk_start"] = offset

        offset += record["chunk_count"]

        record["chunk_end"] = offset

    matrix = np.stack(means)
    passages = np.concatenate(all_chunks, axis=0)

    validate(matrix, len(records))
    validate(passages, offset)

    save_vectors(
        destination / "manuscript-embeddings.npz",
        {
            "normalized_mean": matrix,
            "componentwise_max": np.stack(maxima),
            "chunks": passages,
        },
    )

    write_json(
        destination / "manuscript-index.json",
        records,
    )

    summary = {
        "run_identity": run_id,
        "registry_population": len(registry),
        "embedded_manuscripts": len(records),
        "fulltext_candidates": sum(
            r["source_status"] == "fulltext_candidate"
            for r in records
        ),
        "source_statuses": dict(Counter(
            r["source_status"] for r in records
        )),
        "representations": dict(Counter(
            r["representation"] for r in records
        )),
        "total_chunks": offset,
        "total_words": sum(r["words"] for r in records),
        "total_source_tokens": sum(
            r["source_tokens"] for r in records
        ),
        "manuscript_matrix_shape": list(matrix.shape),
        "passage_matrix_shape": list(passages.shape),
        "cache_hits_current_invocation": embedder.cache_hits,
        "generated_vectors_current_invocation":
            embedder.generated_vectors,
        "api_calls_current_invocation": embedder.api_calls,
        "elapsed_seconds": time.monotonic() - started,
        "matrix_sha256": file_sha256(
            destination / "manuscript-embeddings.npz"
        ),
        "index_sha256": file_sha256(
            destination / "manuscript-index.json"
        ),
        "numerical_validation": "passed",
    }

    write_json(destination / "audit.json", summary)

    print(json.dumps(summary, indent=2))
    print("Output:", destination)

if __name__ == "__main__":
    main()
