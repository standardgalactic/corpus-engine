#!/usr/bin/env python3

import json
import time

from corpus_configuration import inventory_directory

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
)

from corpus_engine.generation import CachedGenerator

from corpus_engine.hierarchical import (
    HierarchicalSummarizer,
)


root = inventory_directory()

selected = json.loads(
    (root / "selected-manuscripts.json").read_text()
)

ordered = sorted(
    selected,
    key=lambda r: r["substantive_words"],
)

candidate = ordered[len(ordered) // 2]

with (root / "eligible-documents.jsonl").open() as f:
    document = next(
        r for r in map(json.loads, f)
        if r["id"] == candidate["document_id"]
    )

text = "\n\n".join([
    "INTRODUCTION\n" + document["introduction"],
    "BODY\n" + document["body"],
    "CONCLUSION\n" + document["conclusion"],
])

model = "granite4.1:3b"

tokenizer = GGUFTokenizer(
    resolve_ollama_model(model)
)

generator = CachedGenerator(
    model,
    root / "generation-cache" / "hierarchical-v1",
)

engine = HierarchicalSummarizer(
    tokenizer,
    generator,
)

print("Title:", document["title"], flush=True)
print("Source words:", len(text.split()), flush=True)
print("Source tokens:", tokenizer.count(text), flush=True)

started = time.monotonic()

intermediate = engine.reduce_document(text)

print("\nIntermediate representation:")
print("Chunks:", intermediate["chunk_count"])
print("Reduction levels:", intermediate["reduction_levels"])
print("Tokens:", intermediate["intermediate_tokens"])

result = engine.synthesize(
    intermediate["intermediate_text"],
    target="400 to 600 words",
    stage="pilot-final",
)

elapsed = time.monotonic() - started

print("\nFINAL SUMMARY\n")
print(result["text"])

print("\nWords:", result["word_count"])
print("Tokens:", result["token_count"])
print("Elapsed seconds:", elapsed)

output = root / "hierarchical-pilot"

output.mkdir(
    parents=True,
    exist_ok=True,
)

record = {
    "document_id": document["id"],
    "title": document["title"],
    "model": model,
    "model_digest": generator.model_digest,
    "tokenizer_sha256": tokenizer.fingerprint(),
    "ollama_version": generator.ollama_version,
    "intermediate": intermediate,
    "summary": result,
    "elapsed_seconds": elapsed,
}

(output / "pilot.json").write_text(
    json.dumps(
        record,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
)
