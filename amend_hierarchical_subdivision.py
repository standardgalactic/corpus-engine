from pathlib import Path

path = Path("corpus_engine/hierarchical.py")
source = path.read_text()

marker = "class HierarchicalSummarizer:"

assert marker in source
assert "class GenerationBudgetExhausted" not in source

source = source.replace(
    marker,
    """class GenerationBudgetExhausted(RuntimeError):
    \"\"\"Generation could not terminate within its budget.\"\"\"


""" + marker,
    1,
)

old = '''                raise RuntimeError(
                    f"Generation exhausted available "
                    f"context at {stage}"
                )'''

new = '''                raise GenerationBudgetExhausted(
                    f"Generation exhausted available "
                    f"context at {stage}"
                )'''

assert old in source
source = source.replace(old, new, 1)

marker = "    def reduce_document("

method = '''    def consolidate_group(self, group, stage):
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

'''

assert marker in source

source = source.replace(
    marker,
    method + marker,
    1,
)

old = '''                prompt = REDUCE_PROMPT.format(
                    text=self.combine(group)
                )

                digest = self.generate(
                    prompt,
                    self.config.reduce_output_tokens,
                    stage=f"reduce-{level}-{i + 1}",
                )

                reduced.append(digest)'''

new = '''                reduced.extend(
                    self.consolidate_group(
                        group,
                        stage=f"reduce-{level}-{i + 1}",
                    )
                )'''

assert old in source
source = source.replace(old, new, 1)

source = source.replace(
    'version: str = "1.1-development"',
    'version: str = "1.2-development"',
)

path.write_text(source)

print("Installed adaptive reduction subdivision.")
