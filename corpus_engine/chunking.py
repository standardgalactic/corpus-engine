"""Token-bounded text segmentation."""


def token_windows(
    tokenizer,
    text,
    max_tokens=512,
    overlap=64,
):
    if max_tokens <= 0:
        raise ValueError(
            "max_tokens must be positive"
        )

    if not 0 <= overlap < max_tokens:
        raise ValueError(
            "Invalid token overlap"
        )

    tokens = tokenizer.encode(text)
    start = 0

    while start < len(tokens):
        end = min(
            start + max_tokens,
            len(tokens),
        )

        yield {
            "token_start": start,
            "token_end": end,
            "token_count": end - start,
            "tokens": tokens[start:end],
        }

        if end == len(tokens):
            break

        start = end - overlap


def matched_excerpt(
    tokenizer,
    text,
    target_tokens,
    position="start",
):
    if target_tokens <= 0:
        raise ValueError(
            "Target must be positive"
        )

    if position not in {"start", "end"}:
        raise ValueError(
            "Invalid excerpt position"
        )

    tokens = tokenizer.encode(text)

    if len(tokens) < target_tokens:
        return {
            "status": "unavailable",
            "available_tokens": len(tokens),
            "target_tokens": target_tokens,
        }

    if position == "start":
        excerpt = tokens[:target_tokens]
    else:
        excerpt = tokens[-target_tokens:]

    try:
        result = tokenizer.decode(excerpt)
    except UnicodeDecodeError:
        return {
            "status": "invalid_unicode_boundary",
            "target_tokens": target_tokens,
        }

    actual = tokenizer.count(result)

    return {
        "status": (
            "ok"
            if actual == target_tokens
            else "tokenization_mismatch"
        ),
        "text": result,
        "target_tokens": target_tokens,
        "actual_tokens": actual,
        "position": position,
    }
