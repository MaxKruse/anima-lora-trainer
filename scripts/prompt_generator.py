"""Generate evaluation and test prompts from a pool of tags."""

import random


def generate_test_prompt(tags: list[str], num_tags: int = 10, seed: int = 42) -> str:
    """Generate a test prompt from training data tags.

    Combines "masterpiece" with a random subset of tags from the training
    dataset's caption files. Uses a fixed seed for reproducibility.

    Args:
        tags: Pool of unique tags extracted from training captions.
        num_tags: Number of random tags to include (default: 10).
        seed: Random seed for deterministic selection.

    Returns:
        Prompt string like "masterpiece tag1 tag2 ... tag10".
        Returns just "masterpiece" if no tags are available.
    """
    if not tags:
        return "masterpiece"

    rng = random.Random(seed)
    selected = rng.sample(tags, min(len(tags), num_tags))

    return "masterpiece, " + ", ".join(selected)
