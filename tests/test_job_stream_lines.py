"""stream_lines: terminal-style carriage-return handling for job output."""

import os
import threading

from app.backend import job_runtime
from app.backend.job_runtime import stream_lines


def _drain(payload: bytes) -> list[str]:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, payload)
    os.close(write_fd)
    stream = os.fdopen(read_fd, "rb", buffering=0)
    lines: list[str] = []
    try:
        stream_lines(stream, lines.append, threading.Event())
    finally:
        stream.close()
    return lines


def test_carriage_return_updates_collapse_to_the_final_text():
    assert _drain(b"progress 10%\rprogress 20%\rprogress 30%\nnext\n") == [
        "progress 30%",
        "next",
    ]


def test_crlf_is_one_line_break():
    assert _drain(b"one\r\ntwo\r\n") == ["one", "two"]


def test_carriage_return_without_newline_keeps_the_last_update():
    assert _drain(b"a\rb\rc") == ["c"]


def test_partial_line_is_flushed_at_eof():
    assert _drain(b"done") == ["done"]


def test_blank_carriage_return_lines_are_dropped():
    assert _drain(b"\r\n\n") == []


def test_chunk_boundaries_do_not_change_line_semantics(monkeypatch):
    chunks = iter([b"hello\r", b"\nworld", b" 10%\rwor", b"ld 20%\n"])

    def fake_read(fd, size):
        return next(chunks, b"")

    class _Stream:
        def fileno(self):
            return 0

    monkeypatch.setattr(job_runtime.os, "read", fake_read)
    lines: list[str] = []
    stream_lines(_Stream(), lines.append, threading.Event())
    assert lines == ["hello", "world 20%"]
