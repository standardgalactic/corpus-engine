#!/usr/bin/env python3

import json
import time
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MODEL = "nomic-embed-text"
API = "http://localhost:11434/api/embed"
BATCH_SIZE = 16

DEST = Path("embeddings/nomic-embed-text/v1")
DEST.mkdir(parents=True, exist_ok=True)


def embed(texts):
    payload = {
        "model": MODEL,
        "input": [
            "clustering: " + text
            for text in texts
        ],
        "truncate": False,
        "keep_alive": "15m",
    }

    request = urllib.request.Request(
        API,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(
        request, timeout=600
    ) as response:
        result = json.load(response)

    vectors = np.asarray(
        result["embeddings"],
        dtype=np.float32,
    )

    if len(vectors) != len(texts):
        raise ValueError("Embedding count mismatch")

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite embedding values")

    norms = np.linalg.norm(
        vectors, axis=1, keepdims=True
    )

    if np.any(norms == 0):
        raise ValueError("Zero-length embedding")

    return vectors / norms


def process(name, records):
    directory = DEST / name
    directory.mkdir(exist_ok=True)

    started = time.monotonic()
    total = len(records)

    print(f"\nCollection: {name}")
    print(f"Records: {total}")

    for offset in range(0, total, BATCH_SIZE):

        batch = records[offset:offset+BATCH_SIZE]

        pending = [
            record for record in batch
            if not (directory / (
                record["id"] + ".npy"
            )).exists()
        ]

        if pending:
            vectors = embed([
                record["text"]
                for record in pending
            ])

            for record, vector in zip(
                pending, vectors
            ):
                target = directory / (
                    record["id"] + ".npy"
                )

                temporary = target.with_suffix(".tmp")

                with temporary.open("wb") as f:
                    np.save(f, vector)

                temporary.replace(target)

        done = min(offset + BATCH_SIZE, total)

        print(
            f"[{done}/{total}] "
            f"{time.monotonic()-started:.1f}s",
            flush=True,
        )

    matrix = np.stack([
        np.load(directory / (r["id"] + ".npy"))
        for r in records
    ])

    np.save(DEST / f"{name}.npy", matrix)

    (DEST / f"{name}.json").write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        )
    )

    print(f"Matrix shape: {matrix.shape}")
    print(f"Matrix size: {matrix.nbytes:,} bytes")


# Original authorial abstracts

catalogue = [
    json.loads(line)
    for line in Path(
        "metadata/abstracts-clean.jsonl"
    ).read_text().splitlines()
    if line.strip()
]

abstracts = [
    {
        "id": r["id"],
        "title": r["title_clean"],
        "text": (
            r["title_clean"] + "\n\n"
            + (r["abstract_clean"] or r["abstract"])
        ),
        "paths": r["paths"],
    }
    for r in catalogue
    if r["abstract"].strip()
]

# Machine-generated conceptual vocabulary

frequencies = json.loads(
    Path(
        "metadata/category-frequencies.json"
    ).read_text()
)

concepts = [
    {
        "id": hashlib.sha256(
            term.encode()
        ).hexdigest(),
        "text": term,
        "frequency": count,
    }
    for term, count in sorted(
        frequencies["conceptual_families"].items()
    )
]

process("abstracts", abstracts)
process("concepts", concepts)
