"""Extract unique tags from .txt caption files in a directory."""

from pathlib import Path


def split_tags(text: str) -> list[str]:
    """Split a comma-separated tag string into clean tag strings.

    Strips whitespace around each tag and drops empty entries. No case
    change - callers that need lowercase tags apply .lower() themselves.
    """
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def extract_tags(directory: str) -> list[str]:
    """Read all .txt files in *directory* and return a sorted list of unique tags.

    Tags are comma-separated (e.g. "1girl, red hair, large breasts");
    spaces inside a tag are kept. Empty captions are ignored.
    """
    tags: set[str] = set()

    for file_path in sorted(Path(directory).glob("*.txt")):
        content = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            continue

        for tag in split_tags(content):
            tags.add(tag.lower())

    return sorted(tags)
