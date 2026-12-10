# Representation records

This is an **example**, not the frozen experiment configuration and not an observed output.

A real run writes one record per manuscript, representation and (where applicable) random seed, preferably to versioned JSONL. A record preserves the source hash, ancestry, prompt hash, model digest, tokenizer identity, section provenance, truncation, pooling, elapsed time, and resulting text or a referenced content object.

The experiment-wide immutable parameters are defined in `configurations/representational-sufficiency-v1.json`. Fields with null in the example must be populated whenever applicable, before accepting an output into the confirmatory dataset.
