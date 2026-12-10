"""Cached local language-model generation."""

import hashlib
import json
import time
import urllib.request

from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def request_json(url, payload=None):
    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None
        else None
    )

    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=1800,
    ) as response:
        return json.load(response)


class CachedGenerator:

    def __init__(
        self,
        model,
        cache_directory,
        base_url="http://localhost:11434",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")

        self.cache = Path(cache_directory)

        self.cache.mkdir(
            parents=True,
            exist_ok=True,
        )

        models = request_json(
            self.base_url + "/api/tags"
        )["models"]

        matches = [
            m for m in models
            if m["name"] == model
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Cannot identify model {model}"
            )

        self.model_digest = matches[0]["digest"]

        self.ollama_version = request_json(
            self.base_url + "/api/version"
        )["version"]

    def generate(
        self,
        prompt,
        num_predict=512,
        num_ctx=8192,
        seed=42,
    ):
        options = {
            "temperature": 0,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }

        identity = {
            "model": self.model,
            "model_digest": self.model_digest,
            "ollama_version": self.ollama_version,
            "prompt": prompt,
            "options": options,
            "raw": True,
        }

        key = fingerprint(identity)

        path = self.cache / f"{key}.json"

        if path.exists():
            record = json.loads(
                path.read_text(encoding="utf-8")
            )

            if record["identity"] != identity:
                raise RuntimeError(
                    "Cache identity mismatch"
                )

            return record

        started = time.monotonic()

        result = request_json(
            self.base_url + "/api/generate",
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "raw": True,
                "keep_alive": "15m",
                "options": options,
            },
        )

        text = result.get(
            "response", ""
        ).strip()

        if not text:
            raise RuntimeError(
                "Empty generated response"
            )

        record = {
            "cache_key": key,
            "identity": identity,
            "text": text,
            "elapsed_seconds":
                time.monotonic() - started,
            "prompt_eval_count":
                result.get("prompt_eval_count"),
            "eval_count":
                result.get("eval_count"),
            "done_reason":
                result.get("done_reason"),
        }

        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                record,
                indent=2,
                ensure_ascii=False,
            ) + "\n",
            encoding="utf-8",
        )

        temporary.replace(path)

        return record
