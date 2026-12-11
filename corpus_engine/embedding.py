"""Cached local semantic embeddings."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)

    if not np.isfinite(vector).all() or norm == 0:
        raise ValueError("Invalid embedding")

    return vector / norm


class CachedEmbedder:

    def __init__(
        self,
        model,
        cache_directory,
        prefix="clustering: ",
        batch_size=16,
        base_url="http://localhost:11434",
    ):
        self.model = model
        self.prefix = prefix
        self.batch_size = batch_size
        self.base_url = base_url

        tags = self.request("/api/tags")

        matches = [
            r for r in tags["models"]
            if r["name"] in {model, model + ":latest"}
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Cannot uniquely identify model {model}"
            )

        self.identity = {
            "model": matches[0]["name"],
            "model_digest": matches[0]["digest"],
            "ollama_version": self.request(
                "/api/version"
            )["version"],
            "prefix": prefix,
            "truncate": False,
        }

        self.cache = (
            Path(cache_directory)
            / fingerprint(self.identity)[:16]
        )
        self.cache.mkdir(parents=True, exist_ok=True)

        self.cache_hits = 0
        self.generated_vectors = 0
        self.api_calls = 0
        self.dimension = None

    def request(self, endpoint, payload=None):
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=(
                json.dumps(payload).encode()
                if payload is not None else None
            ),
            headers={"Content-Type": "application/json"},
        )

        with urllib.request.urlopen(
            request, timeout=600
        ) as response:
            return json.load(response)

    def validate(self, vector):
        vector = np.asarray(vector, dtype=np.float32)

        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("Invalid vector shape")

        if not np.isfinite(vector).all():
            raise ValueError("Nonfinite vector")

        if not np.isclose(
            np.linalg.norm(vector), 1.0, atol=1e-5
        ):
            raise ValueError("Non-normalized vector")

        if self.dimension is None:
            self.dimension = vector.size

        if vector.size != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        return vector

    def key(self, text):
        return fingerprint({
            "identity": self.identity,
            "text": text,
        })

    def read_cache(self, path):
        if not path.exists():
            return None

        try:
            vector = self.validate(
                np.load(path, allow_pickle=False)
            )
        except (ValueError, OSError, EOFError):
            quarantine = self.cache / "quarantine"
            quarantine.mkdir(exist_ok=True)

            destination = quarantine / path.name

            index = 1
            while destination.exists():
                destination = quarantine / (
                    f"{path.stem}-{index}.npy"
                )
                index += 1

            path.rename(destination)
            return None

        self.cache_hits += 1
        return vector

    def write_cache(self, path, vector):
        temporary = path.with_suffix(".tmp")

        with temporary.open("wb") as handle:
            np.save(handle, vector)
            handle.flush()
            os.fsync(handle.fileno())

        temporary.replace(path)

        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def embed(self, texts):
        results = [None] * len(texts)
        pending = {}

        for i, text in enumerate(texts):
            key = self.key(text)
            path = self.cache / f"{key}.npy"
            vector = self.read_cache(path)

            if vector is not None:
                results[i] = vector
            else:
                if key not in pending:
                    pending[key] = {
                        "text": text,
                        "indices": [],
                    }

                pending[key]["indices"].append(i)

        items = list(pending.items())

        for offset in range(
            0, len(items), self.batch_size
        ):
            batch = items[
                offset:offset + self.batch_size
            ]

            response = self.request(
                "/api/embed",
                {
                    "model": self.model,
                    "input": [
                        self.prefix + record["text"]
                        for _, record in batch
                    ],
                    "truncate": False,
                    "keep_alive": "15m",
                },
            )

            self.api_calls += 1
            vectors = response["embeddings"]

            if len(vectors) != len(batch):
                raise ValueError(
                    "Embedding count mismatch"
                )

            for (key, record), vector in zip(
                batch, vectors
            ):
                vector = self.validate(normalize(vector))

                self.write_cache(
                    self.cache / f"{key}.npy",
                    vector,
                )

                self.generated_vectors += 1

                for index in record["indices"]:
                    results[index] = vector

        return np.stack(results)
