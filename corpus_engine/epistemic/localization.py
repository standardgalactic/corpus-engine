"""Proposition-conditioned verbatim evidence localization."""

import re
import hashlib

from sklearn.feature_extraction.text import TfidfVectorizer


VERSION = "lexical-localization-v1"


def sentence_spans(text):
    """Return sentence-like spans with original character offsets."""

    boundaries = [0]

    for match in re.finditer(
        r'(?<=[.!?])\s+(?=[A-Z])',
        text,
    ):
        boundaries.append(match.end())

    boundaries.append(len(text))

    spans = []

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:],
    ):

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end-1].isspace():
            end -= 1

        if start < end:
            spans.append((start, end))

    return spans


def candidate_windows(text, max_sentences=3):
    """Enumerate contiguous sentence windows."""

    sentences = sentence_spans(text)

    candidates = []

    for i in range(len(sentences)):

        for size in range(1, max_sentences + 1):

            j = i + size - 1

            if j >= len(sentences):
                break

            start = sentences[i][0]
            end = sentences[j][1]

            passage = text[start:end]

            candidates.append({
                "char_start": start,
                "char_end": end,
                "sentence_start": i,
                "sentence_end": j + 1,
                "sentence_count": size,
                "text": passage,
                "sha256": hashlib.sha256(
                    passage.encode("utf-8")
                ).hexdigest(),
            })

    return candidates


def rank_candidates(
    proposition,
    candidates,
    method="word",
):

    if not candidates:
        return []

    if method == "word":

        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=True,
            sublinear_tf=True,
            norm="l2",
        )

    elif method == "character":

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
            norm="l2",
        )

    else:
        raise ValueError(method)

    texts = [
        candidate["text"]
        for candidate in candidates
    ]

    try:

        matrix = vectorizer.fit_transform(texts)

        query = vectorizer.transform(
            [proposition]
        )

        similarities = (
            matrix @ query.T
        ).toarray().ravel()

    except ValueError:

        similarities = [0.0] * len(candidates)

    ranked = [
        {
            **candidate,
            "score": float(score),
            "method": method,
        }
        for candidate, score in zip(
            candidates,
            similarities,
        )
    ]

    ranked.sort(
        key=lambda candidate: (
            -candidate["score"],
            candidate["sentence_count"],
            candidate["char_start"],
        )
    )

    return ranked


def localize(
    proposition,
    text,
    method="word",
    max_sentences=3,
):

    candidates = candidate_windows(
        text,
        max_sentences=max_sentences,
    )

    ranked = rank_candidates(
        proposition,
        candidates,
        method=method,
    )

    selected = (
        ranked[0]
        if ranked and ranked[0]["score"] > 0
        else None
    )

    return {
        "version": VERSION,
        "method": method,
        "candidate_count": len(candidates),
        "selected": selected,
        "ranked": ranked,
    }


def span_overlap(selected, reference):
    """Character-offset localization agreement."""

    a = selected["char_start"]
    b = selected["char_end"]

    c = reference["char_start"]
    d = reference["char_end"]

    intersection = max(
        0,
        min(b, d) - max(a, c),
    )

    selected_length = b - a
    reference_length = d - c

    precision = (
        intersection / selected_length
        if selected_length else 0.0
    )

    recall = (
        intersection / reference_length
        if reference_length else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    union = (
        selected_length
        + reference_length
        - intersection
    )

    return {
        "exact": a == c and b == d,
        "intersection": intersection,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": (
            intersection / union
            if union else 0.0
        ),
        "contains_reference": a <= c and b >= d,
        "within_reference": c <= a and b <= d,
    }
