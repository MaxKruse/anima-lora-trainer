"""SSE reconnect, replay and log volume (0.15).

Drives the real job manager and the real /api/jobs/<id>/stream route with
short-lived sidecar processes (no GPU, no network). Covers:

* a finished job replays all retained events and then emits the final
  done event (no id: line, so EventSource keeps the last event seq);
* a dropped connection reconnects with Last-Event-ID (or ?after=) and
  resumes exactly after the last delivered event, with no duplicate ids;
* an invalid Last-Event-ID falls back to the ?after= cursor;
* a large log volume (2000 lines, inside the ring caps) streams every
  line in order and matches the log endpoint / persisted log file tail;
* the event ring caps drop the oldest events: a cursor from before the
  ring gets what remains (a seq gap, never duplicates).

The ring caps are job_runtime._LOG_CAP (3000 lines) and _EVENT_CAP (5000
events). A job whose output produces more events than _EVENT_CAP keeps
the newest 5000 in the ring; SSE replay starts at the oldest retained
event, so clients see a gap but never a duplicate.
"""

import json
import sys
import time

import pytest
from conftest import wait_for
from fastapi.testclient import TestClient

from app.backend import job_runtime
from app.backend.job_runtime import Job

TERMINAL = ("completed", "failed", "cancelled")


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    """jobs.py + config pointed at throwaway dirs, empty registry, real app."""
    import app.backend.config as config
    import app.backend.jobs as jm

    jobs_dir = tmp_path / "jobs"
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    jobs_dir.mkdir()
    monkeypatch.setattr(jm, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(config, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(jm, "DATASETS_DIR", datasets)
    monkeypatch.setattr(config, "DATASETS_DIR", datasets)
    monkeypatch.setattr(jm, "_JOBS", {})
    from app.backend import main

    return jm, jobs_dir, TestClient(main.app)


def start_sidecar(jm, code: str) -> Job:
    return jm.start_sidecar(
        "prep", "sse probe", [sys.executable, "-c", code]
    )


def read_events(response, limit: int | None = None, stop_on_done: bool = False):
    """Parse SSE lines into (id or None, event) pairs.

    Stops early on the done event or after `limit` events, leaving the
    response to be closed by the caller (simulates a dropped connection).
    """
    events = []
    event_id = None
    for line in response.iter_lines():
        if line.startswith("id: "):
            event_id = line[len("id: "):]
        elif line.startswith("data: "):
            data = json.loads(line[len("data: "):])
            events.append((event_id, data))
            event_id = None
            if stop_on_done and data.get("type") == "done":
                break
            if limit is not None and len(events) >= limit:
                break
    return events


def stream_job(client, job_id: str, after=None, last_event_id=None,
               limit=None, stop_on_done=True):
    params = {"after": after} if after is not None else None
    headers = (
        {"Last-Event-ID": str(last_event_id)}
        if last_event_id is not None
        else None
    )
    with client.stream(
        "GET", f"/api/jobs/{job_id}/stream", params=params, headers=headers
    ) as response:
        assert response.status_code == 200, response.status_code
        return read_events(
            response, limit=limit, stop_on_done=stop_on_done
        )


def event_ids(events) -> list[int]:
    """All non-done event ids; every one must be present and numeric."""
    ids = []
    for event_id, event in events:
        if event.get("type") == "done":
            assert event_id is None, "done must not advance the resume cursor"
            continue
        assert event_id is not None, event
        ids.append(int(event_id))
    return ids


def log_lines(events) -> list[str]:
    """Output log lines (the server's `$ command` echo is excluded)."""
    return [
        event["line"]
        for _, event in events
        if event.get("type") == "log"
        and not event["line"].startswith("$ ")
    ]


def assert_increasing_unique(ids: list[int]) -> None:
    assert ids == sorted(ids), ids
    assert len(set(ids)) == len(ids), ids


def assert_targets_match_events(events) -> None:
    """Every retained event id matches the seq carried in its payload."""
    for event_id, event in events:
        if event.get("type") != "done":
            assert int(event_id) == event["seq"]


def test_finished_job_replays_all_events_then_done(studio):
    jm, _, client = studio
    code = "for i in range(5): print(f'line-{i}', flush=True)"
    job = start_sidecar(jm, code)
    assert wait_for(lambda: job.finished_at is not None, 15)

    # No stop_on_done: the stream must close by itself right after done.
    events = stream_job(client, job.id, stop_on_done=False)
    assert events[-1][1] == {"type": "done", "status": "completed"}
    assert sum(1 for _, e in events if e.get("type") == "done") == 1
    ids = event_ids(events)
    assert_increasing_unique(ids)
    assert ids[0] == 1
    assert_targets_match_events(events)
    assert log_lines(events) == [f"line-{i}" for i in range(5)]

    listed = {j["id"]: j for j in client.get("/api/jobs").json()}[job.id]
    assert "log_tail" not in listed
    assert listed["event_count"] == ids[-1]


def test_carriage_return_progress_updates_become_one_log_line(studio):
    jm, _, client = studio
    code = (
        "import sys, time\n"
        "sys.stdout.write('progress 10%\\rprogress 20%\\rprogress 100%\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.05)\n"
    )
    job = start_sidecar(jm, code)
    assert wait_for(lambda: job.finished_at is not None, 15)

    events = stream_job(client, job.id)
    assert log_lines(events) == ["progress 100%"]
    tail = client.get(f"/api/jobs/{job.id}/log", params={"tail": 50}).json()
    assert [line for line in tail["lines"] if not line.startswith("$ ")] == [
        "progress 100%"
    ]


def test_reconnect_with_last_event_id_resumes_without_duplicates(studio):
    jm, _, client = studio
    code = (
        "import time\n"
        "for i in range(20):\n"
        "    print(f'stream-{i:02d}', flush=True)\n"
        "    time.sleep(0.05)\n"
    )
    job = start_sidecar(jm, code)

    first = stream_job(
        client, job.id, limit=6, stop_on_done=False
    )
    assert len(first) == 6
    last_id = event_ids(first)[-1]

    second = stream_job(client, job.id, last_event_id=last_id)
    assert second[-1][1]["type"] == "done"
    assert second[-1][1]["status"] == "completed"
    assert second[0][0] == str(last_id + 1)

    combined = first + second
    ids = event_ids(combined)
    assert_increasing_unique(ids)
    assert_targets_match_events(combined)
    assert log_lines(combined) == [f"stream-{i:02d}" for i in range(20)]
    # A finished job reconnected past its last event only gets done.
    past_end = stream_job(client, job.id, last_event_id=ids[-1])
    assert [e for _, e in past_end] == [{"type": "done", "status": "completed"}]


def test_after_fallback_and_invalid_last_event_id(studio):
    jm, _, client = studio
    code = "for i in range(30): print(f'row-{i:02d}', flush=True)"
    job = start_sidecar(jm, code)
    assert wait_for(lambda: job.finished_at is not None, 15)

    full = stream_job(client, job.id)
    ids = event_ids(full)
    mid = ids[len(ids) // 2]

    by_after = stream_job(client, job.id, after=mid)
    assert event_ids(by_after) == [i for i in ids if i > mid]
    assert [e for _, e in by_after][-1] == {"type": "done", "status": "completed"}

    # A malformed Last-Event-ID keeps the ?after= cursor instead of failing.
    fallback = stream_job(
        client, job.id, after=mid, last_event_id="not-an-int"
    )
    assert event_ids(fallback) == [i for i in ids if i > mid]

    # A valid Last-Event-ID wins over ?after= (the browser's reconnect cursor).
    header_wins = stream_job(
        client, job.id, after=0, last_event_id=mid
    )
    assert event_ids(header_wins) == [i for i in ids if i > mid]

    # Negative cursors clamp to the start of the retained ring.
    negative = stream_job(client, job.id, last_event_id=-5)
    assert event_ids(negative) == ids


def test_large_log_volume_streams_in_order_without_duplicates(studio):
    jm, jobs_dir, client = studio
    count = 2000
    code = f"for i in range({count}): print(f'volume-{{i:04d}}', flush=True)"
    job = start_sidecar(jm, code)
    assert wait_for(lambda: job.finished_at is not None, 30)
    assert job.status == "completed", job.error

    events = stream_job(client, job.id)
    assert events[-1][1] == {"type": "done", "status": "completed"}
    ids = event_ids(events)
    assert_increasing_unique(ids)
    assert_targets_match_events(events)
    expected = [f"volume-{i:04d}" for i in range(count)]
    assert log_lines(events) == expected
    # 2000 log lines plus status/done events fit inside the event ring cap.
    assert ids[-1] < job_runtime._EVENT_CAP

    listed = {j["id"]: j for j in client.get("/api/jobs").json()}[job.id]
    assert "log_tail" not in listed
    assert listed["event_count"] == ids[-1]

    tail = client.get(f"/api/jobs/{job.id}/log", params={"tail": 500}).json()
    assert tail["lines"] == expected[-500:]
    assert tail["source"] == "memory"

    persisted = jobs_dir / "logs" / f"{job.id}.log"
    assert persisted.read_text(encoding="utf-8").splitlines() == expected


def test_event_ring_cap_drops_oldest_and_resume_gets_remaining(
    studio, monkeypatch
):
    """Past _EVENT_CAP the oldest events leave the ring. Replaying from a
    cursor before the ring yields the oldest retained event onward (a seq
    gap, never a duplicate); a cursor at the end yields only done."""
    jm, _, client = studio
    monkeypatch.setattr(job_runtime, "_EVENT_CAP", 100)
    total = 150
    job = Job(
        id="train-cap",
        kind="train",
        label="cap",
        dataset="",
        training_type="",
        lora_names=[],
        command=[],
        status="failed",
        error="train interrupted - the app or backend was closed mid-run",
        disk_job=True,
    )
    for i in range(total):
        job.emit("log", line=f"cap-{i:04d}")
    job.finished_at = time.time()
    with jm._JOBS_LOCK:
        jm._JOBS[job.id] = job

    events = stream_job(client, job.id)
    ids = event_ids(events)
    assert len(ids) == 100
    assert ids[0] == total - 100 + 1
    assert ids == list(range(total - 100 + 1, total + 1))
    assert [e for _, e in events][-1] == {
        "type": "done",
        "status": "failed",
    }

    # A cursor from before the retained ring gets the remaining events.
    old_cursor = stream_job(client, job.id, last_event_id=10)
    assert event_ids(old_cursor) == ids

    at_end = stream_job(client, job.id, last_event_id=total)
    assert [e for _, e in at_end] == [{"type": "done", "status": "failed"}]
