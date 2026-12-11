import json

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
)


examples = [
    "Intelligence as structural compression.",
    "The preservation of admissible continuations.",
    r"\nabla_\mu T^{\mu\nu} = 0",
    "Irreversibility, entropy, and semantic geometry.",
    "Behaviour, judgement, and organisation.",
    "α + β → γ",
]


for model in [
    "granite4.1:3b",
    "nomic-embed-text",
]:
    path = resolve_ollama_model(model)

    tokenizer = GGUFTokenizer(path)

    print(f"\nModel: {model}")
    print(f"GGUF: {path}")
    print(f"SHA256: {tokenizer.fingerprint()}")

    for text in examples:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)

        print(json.dumps({
            "text": text,
            "tokens": tokens,
            "token_count": len(tokens),
            "roundtrip_exact": decoded == text,
            "decoded": decoded,
        }, ensure_ascii=False))

    del tokenizer
