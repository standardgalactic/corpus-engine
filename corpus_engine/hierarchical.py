import re
"""Token-aware hierarchical document summarization."""

import hashlib
import json

from dataclasses import dataclass, asdict


MAP_PROMPT = """Construct a faithful research digest of
the following document fragment.

Preserve:
- substantive claims and definitions;
- mathematical and computational relationships;
- methodological details;
- empirical findings;
- qualifications and limitations;
- distinctions between endorsed and criticized claims.

Do not introduce external information.
Do not assume that every claim discussed is endorsed.
Do not invent conclusions absent from the fragment.

Produce a concise but information-rich digest.
Aim for approximately 200 to 300 words.

DOCUMENT FRAGMENT:

{text}

DIGEST:
"""


REDUCE_PROMPT = """Consolidate the following research
digests into a coherent intermediate representation.

Preserve distinct claims, definitions, methods,
findings, qualifications, and epistemic distinctions.

Remove repetition without removing substantive
differences. Preserve disagreements and uncertainty.

Do not introduce external information.

Aim for approximately 400 to 600 words.

RESEARCH DIGESTS:

{text}

CONSOLIDATED DIGEST:
"""


FINAL_PROMPT = """Construct a faithful research summary
from the following intermediate document representation.

Preserve the central research question, substantive
claims, formal framework, methodology, findings,
limitations, and epistemic stance.

Distinguish claims endorsed by the author from
claims examined, questioned, or rejected.

Do not introduce external information.

{guidance}

Requested summary length: {target}

Return only the summary, without commentary.

DOCUMENT REPRESENTATION:

{text}

SUMMARY:
"""


@dataclass(frozen=True)
class HierarchicalConfig:
    version: str = "1.5-development"
    context_tokens: int = 8192
    chunk_tokens: int = 4096
    overlap_tokens: int = 128
    map_output_tokens: int = 768
    reduce_output_tokens: int = 1024
    reduce_reserved_tokens: int = 3072
    final_output_tokens: int = 1536
    safety_margin: int = 128
    max_reduction_levels: int = 12
    seed: int = 42


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


class GenerationBudgetExhausted(RuntimeError):
    """Generation could not terminate within its budget."""


class HierarchicalSummarizer:

    def __init__(
        self,
        tokenizer,
        generator,
        config=None,
    ):
        self.tokenizer = tokenizer
        self.generator = generator
        self.config = config or HierarchicalConfig()

        self.trace = []

    def count(self, text):
        return self.tokenizer.count(text)

    def fits(self, prompt, output_tokens):
        return (
            self.count(prompt)
            + output_tokens
            + self.config.safety_margin
            <= self.config.context_tokens
        )

    def generate(
        self,
        prompt,
        output_tokens,
        stage,
        allow_expansion=True,
    ):
        prompt_tokens = self.count(prompt)

        available = (
            self.config.context_tokens
            - prompt_tokens
            - self.config.safety_margin
        )

        if output_tokens > available:
            raise RuntimeError(
                f"Context budget exceeded at {stage}"
            )

        budget = output_tokens
        attempt = 0

        while True:

            attempt += 1

            record = self.generator.generate(
                prompt,
                num_predict=budget,
                num_ctx=self.config.context_tokens,
                seed=self.config.seed,
            )

            self.trace.append({
                "stage": stage,
                "attempt": attempt,
                "generation_budget": budget,
                "cache_key": record["cache_key"],
                "prompt_sha256": sha256(prompt),
                "output_sha256": sha256(record["text"]),
                "prompt_tokens": prompt_tokens,
                "output_tokens": self.count(record["text"]),
                "done_reason": record["done_reason"],
                "elapsed_seconds": record["elapsed_seconds"],
            })

            if record["done_reason"] == "stop":
                return record["text"]

            if record["done_reason"] != "length":
                raise RuntimeError(
                    f"Unexpected termination at {stage}: "
                    f"{record['done_reason']}"
                )

            if not allow_expansion:
                raise GenerationBudgetExhausted(
                    f"Bounded generation truncated at {stage}"
                )

            next_budget = min(
                available,
                max(budget + 256, int(budget * 1.5)),
            )

            if next_budget <= budget:
                raise GenerationBudgetExhausted(
                    f"Generation exhausted available "
                    f"context at {stage}"
                )

            print(
                f"Retrying {stage}: "
                f"{budget} -> {next_budget} output tokens",
                flush=True,
            )

            budget = next_budget

    def chunks(self, text):
        tokens = self.tokenizer.encode(text)

        if not tokens:
            raise ValueError("Empty document")

        start = 0

        while start < len(tokens):

            end = min(
                start + self.config.chunk_tokens,
                len(tokens),
            )

            while end > start:
                try:
                    fragment = self.tokenizer.decode(
                        tokens[start:end]
                    )
                    break
                except UnicodeDecodeError:
                    end -= 1
            else:
                raise RuntimeError(
                    "Cannot decode document chunk"
                )

            yield {
                "start": start,
                "end": end,
                "text": fragment,
            }

            if end == len(tokens):
                break

            next_start = max(
                start + 1,
                end - self.config.overlap_tokens,
            )

            while next_start < end:
                try:
                    self.tokenizer.decode(
                        tokens[next_start:end]
                    )
                    break
                except UnicodeDecodeError:
                    next_start += 1

            start = next_start

    def combine(self, texts):
        return "\n\n".join(
            f"[Digest {i + 1}]\n{text}"
            for i, text in enumerate(texts)
        )

    def reduction_groups(self, texts):
        group = []

        for text in texts:

            candidate = group + [text]

            prompt = REDUCE_PROMPT.format(
                text=self.combine(candidate)
            )

            if self.fits(
                prompt,
                self.config.reduce_reserved_tokens,
            ):
                group = candidate
                continue

            if not group:
                raise RuntimeError(
                    "Individual digest exceeds budget"
                )

            yield group
            group = [text]

            if not self.fits(
                REDUCE_PROMPT.format(
                    text=self.combine(group)
                ),
                self.config.reduce_reserved_tokens,
            ):
                raise RuntimeError(
                    "Individual digest exceeds budget"
                )

        if group:
            yield group

    def consolidate_group(self, group, stage):
        """Consolidate a group, subdividing on failure."""

        if not group:
            raise ValueError("Empty reduction group")

        if len(group) == 1:
            return list(group)

        prompt = REDUCE_PROMPT.format(
            text=self.combine(group)
        )

        try:
            digest = self.generate(
                prompt,
                self.config.reduce_output_tokens,
                stage=stage,
            )

            original_tokens = self.count(
                self.combine(group)
            )

            reduced_tokens = self.count(digest)

            if reduced_tokens < original_tokens:
                return [digest]

            print(
                f"Non-compressive reduction at {stage}; "
                "subdividing",
                flush=True,
            )

        except GenerationBudgetExhausted:

            print(
                f"Subdividing {stage}: "
                f"{len(group)} digests",
                flush=True,
            )

        midpoint = len(group) // 2

        left = self.consolidate_group(
            group[:midpoint],
            stage=stage + "-left",
        )

        right = self.consolidate_group(
            group[midpoint:],
            stage=stage + "-right",
        )

        return left + right

    def reduce_document(
        self,
        text,
        reserved_guidance_tokens=1024,
    ):
        self.trace = []

        chunks = list(self.chunks(text))

        digests = []

        for i, chunk in enumerate(chunks):

            prompt = MAP_PROMPT.format(
                text=chunk["text"]
            )

            digest = self.generate(
                prompt,
                self.config.map_output_tokens,
                stage=f"map-{i + 1}",
            )

            digests.append(digest)

            self.trace[-1].update({
                "source_token_start": chunk["start"],
                "source_token_end": chunk["end"],
            })

        level = 0

        while True:

            combined = self.combine(digests)

            final_prompt = FINAL_PROMPT.format(
                guidance="",
                target="400 to 600 words",
                text=combined,
            )

            required = (
                self.count(final_prompt)
                + reserved_guidance_tokens
                + self.config.final_output_tokens
                + self.config.safety_margin
            )

            if required <= self.config.context_tokens:
                break

            level += 1

            if level > self.config.max_reduction_levels:
                raise RuntimeError(
                    "Maximum reduction depth exceeded"
                )

            previous_tokens = self.count(combined)

            reduced = []

            for i, group in enumerate(
                self.reduction_groups(digests)
            ):
                reduced.extend(
                    self.consolidate_group(
                        group,
                        stage=f"reduce-{level}-{i + 1}",
                    )
                )

            digests = reduced

            if (
                self.count(self.combine(digests))
                >= previous_tokens
            ):
                raise RuntimeError(
                    "Reduction did not decrease token count"
                )

        return {
            "source_sha256": sha256(text),
            "source_tokens": self.count(text),
            "chunk_count": len(chunks),
            "reduction_levels": level,
            "intermediate_text": combined,
            "intermediate_tokens": self.count(combined),
            "configuration": asdict(self.config),
            "trace": list(self.trace),
        }

    def synthesize(
        self,
        intermediate,
        target="400 to 600 words",
        guidance="",
        output_tokens=None,
        stage="final",
        allow_expansion=True,
    ):
        if output_tokens is None:
            output_tokens = self.config.final_output_tokens

        # Remove internal digest enumeration before
        # presenting the material to the final summarizer.
        intermediate = re.sub(
            r"(?m)^\\[Digest \\d+\\][ \\t]*\\n?",
            "",
            intermediate,
        )

        prompt = FINAL_PROMPT.format(
            guidance=guidance,
            target=target,
            text=intermediate,
        )

        text = self.generate(
            prompt,
            output_tokens,
            stage=stage,
            allow_expansion=allow_expansion,
        )

        return {
            "text": text,
            "token_count": self.count(text),
            "word_count": len(text.split()),
            "trace": dict(self.trace[-1]),
        }
