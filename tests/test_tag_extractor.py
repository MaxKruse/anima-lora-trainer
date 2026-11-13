"""Tests for tag extraction from caption files."""

from scripts.infer_batch import find_trigger_word
from scripts.tag_extractor import extract_tags, split_tags


class TestExtractTags:
    """Test tag extraction from .txt caption files."""

    def test_returns_all_unique_tags_from_txt_files(self, tmp_path):
        """Given directory with .txt files, returns list of all unique tags."""
        (tmp_path / "img1.txt").write_text("cat, dog")
        (tmp_path / "img2.txt").write_text("dog, bird")
        (tmp_path / "img3.txt").write_text("cat")

        tags = extract_tags(str(tmp_path))

        assert sorted(tags) == ["bird", "cat", "dog"]

    def test_splits_comma_separated_tags(self, tmp_path):
        """Multi-tag captions separated by commas are split into individual tags."""
        (tmp_path / "img1.txt").write_text("red, blue, green")

        tags = extract_tags(str(tmp_path))

        assert sorted(tags) == ["blue", "green", "red"]

    def test_keeps_multi_word_tags_intact(self, tmp_path):
        """Tags are comma-separated; spaces inside a tag stay part of the tag."""
        (tmp_path / "img1.txt").write_text("1girl, red hair, solo")

        tags = extract_tags(str(tmp_path))

        assert tags == ["1girl", "red hair", "solo"]

    def test_ignores_empty_caption_files(self, tmp_path):
        """Empty caption files should not contribute any tags."""
        (tmp_path / "img1.txt").write_text("")
        (tmp_path / "img2.txt").write_text("  \n  ")
        (tmp_path / "img3.txt").write_text("valid_tag")

        tags = extract_tags(str(tmp_path))

        assert tags == ["valid_tag"]

    def test_handles_missing_captions_gracefully(self, tmp_path):
        """Directory with no .txt files should return empty list, not crash."""
        (tmp_path / "img1.jpg").write_bytes(b"\xff\xd8\xff")
        (tmp_path / "img2.png").write_bytes(b"\x89PNG")

        tags = extract_tags(str(tmp_path))

        assert tags == []


def test_split_tags_helper():
    assert split_tags("1girl, red hair, solo") == ["1girl", "red hair", "solo"]
    assert split_tags("") == []
    assert split_tags("  ,  a ,  , b,  ") == ["a", "b"]
    # split_tags does not change case; callers lower() where needed
    assert split_tags("Solo, SOLO") == ["Solo", "SOLO"]


def test_trigger_word_keeps_multi_word_tags(tmp_path):
    """Trigger detection must treat 'red hair' as one tag, not 'red' + 'hair'."""
    (tmp_path / "a.txt").write_text("1girl, red hair, solo")
    (tmp_path / "b.txt").write_text("1girl, red hair, dog")

    assert find_trigger_word(str(tmp_path)) == "red hair"
