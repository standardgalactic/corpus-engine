from pathlib import Path

engine = Path("corpus_engine/hierarchical.py")
runner = Path("generate_hierarchical_representations.py")

source = engine.read_text()

old = '''        output_tokens,
        stage,
    ):
        prompt_tokens = self.count(prompt)'''

new = '''        output_tokens,
        stage,
        allow_expansion=True,
    ):
        prompt_tokens = self.count(prompt)'''

assert old in source
source = source.replace(old, new, 1)

marker = '''            next_budget = min(
                available,'''

replacement = '''            if not allow_expansion:
                raise GenerationBudgetExhausted(
                    f"Bounded generation truncated at {stage}"
                )

            next_budget = min(
                available,'''

assert marker in source
source = source.replace(marker, replacement, 1)

old = '''        stage="final",
    ):'''

new = '''        stage="final",
        allow_expansion=True,
    ):'''

assert old in source
source = source.replace(old, new, 1)

old = '''            output_tokens,
            stage=stage,
        )'''

new = '''            output_tokens,
            stage=stage,
            allow_expansion=allow_expansion,
        )'''

assert old in source
source = source.replace(old, new, 1)

source = source.replace(
    'version: str = "1.3-development"',
    'version: str = "1.4-development"',
)

runner_source = runner.read_text()

old = '''    requested = target_tokens

    for attempt'''

new = '''    requested = target_tokens

    # Fixed ceiling relative to the actual target,
    # not the progressively adjusted prompt target.
    generation_ceiling = (
        (5 * target_tokens + 3) // 4 + 64
    )

    for attempt'''

assert old in runner_source
runner_source = runner_source.replace(old, new, 1)

old = '''                guidance="",
                stage=f"{stage}-attempt-{attempt}",
            )'''

new = '''                guidance="",
                output_tokens=generation_ceiling,
                allow_expansion=False,
                stage=f"{stage}-attempt-{attempt}",
            )'''

assert old in runner_source
runner_source = runner_source.replace(old, new, 1)

old = '''                "error": str(exc),
            })
            continue'''

new = '''                "error": str(exc),
                "generation_ceiling": generation_ceiling,
            })

            # A truncated output exceeded the ceiling.
            # Request a shorter response on the next attempt.
            requested = max(1, round(requested * 0.7))

            continue'''

assert old in runner_source
runner_source = runner_source.replace(old, new, 1)

old = '''        "matching_tolerance": MATCH_TOLERANCE,'''

new = '''        "matching_tolerance": MATCH_TOLERANCE,
        "matching_generation_policy": {
            "adaptive_expansion": False,
            "ceiling_multiplier": 1.25,
            "ceiling_additive_tokens": 64,
            "truncation_target_multiplier": 0.7,
        },'''

assert old in runner_source
runner_source = runner_source.replace(old, new, 1)

engine.write_text(source)
runner.write_text(runner_source)

print("Installed bounded final synthesis policy.")
