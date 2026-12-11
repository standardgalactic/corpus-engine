"""Exact token accounting using a local GGUF tokenizer."""

import hashlib
import subprocess

from pathlib import Path


def resolve_ollama_model(model):
    result = subprocess.check_output(
        ["ollama", "show", model, "--modelfile"],
        text=True,
    )

    for line in result.splitlines():
        if line.startswith("FROM "):
            path = Path(
                line[5:].strip().strip('"')
            ).expanduser()

            if path.is_file():
                return path.resolve()

    raise RuntimeError(
        f"Cannot resolve local GGUF for {model}"
    )


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


class GGUFTokenizer:

    def __init__(self, path):
        from llama_cpp import Llama

        self.path = Path(path).resolve()

        self.model = Llama(
            model_path=str(self.path),
            vocab_only=True,
            n_gpu_layers=0,
            verbose=False,
        )

    def encode(self, text):
        return self.model.tokenize(
            text.encode("utf-8"),
            add_bos=False,
            special=False,
        )

    def decode(self, tokens):
        return self.model.detokenize(
            list(tokens)
        ).decode("utf-8", errors="strict")

    def count(self, text):
        return len(self.encode(text))

    def fingerprint(self):
        return file_sha256(self.path)
