from pathlib import Path

path = Path("corpus_engine/hierarchical.py")
source = path.read_text()

start = source.index("    def generate(\n")
end = source.index("    def chunks(", start)

replacement = '''    def generate(
        self,
        prompt,
        output_tokens,
        stage,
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

            next_budget = min(
                available,
                max(budget + 256, int(budget * 1.5)),
            )

            if next_budget <= budget:
                raise RuntimeError(
                    f"Generation exhausted available "
                    f"context at {stage}"
                )

            print(
                f"Retrying {stage}: "
                f"{budget} -> {next_budget} output tokens",
                flush=True,
            )

            budget = next_budget

'''

source = (
    source[:start]
    + replacement
    + source[end:]
)

source = source.replace(
    'version: str = "1.0-development"',
    'version: str = "1.1-development"',
)

path.write_text(source)

print("Installed adaptive generation recovery.")
