"""Job listing, cancellation and SSE stream routes."""

import json

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse

from app.backend import jobs as jm

router = APIRouter()


@router.get("/jobs")
def jobs_list() -> list[dict]:
    return [j.view() for j in jm.list_jobs()]


@router.post("/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> dict:
    if not jm.cancel_job(job_id):
        raise HTTPException(status_code=409, detail="job is not running")
    return {"cancelled": True}


@router.get("/jobs/{job_id}/stream")
def job_stream(
    job_id: str,
    after: int = 0,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """SSE: log lines + status snapshots (1 Hz; loss every 4th).

    Events carry `id: <seq>` so a browser EventSource reconnect sends
    Last-Event-ID and resumes after the last delivered event instead of
    replaying its whole history through a stale ?after= cursor.
    """
    job = jm.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    resume = after
    if last_event_id is not None:
        try:
            resume = int(last_event_id)
        except ValueError:
            pass
    resume = max(0, resume)

    def gen():
        seq = resume
        while True:
            new = job.events_after(seq)
            for e in new:
                seq = e["seq"]
                yield f"id: {seq}\ndata: {json.dumps(e)}\n\n"
            if job.finished_at is not None and seq >= job.event_count():
                yield f"data: {json.dumps({'type': 'done', 'status': job.status})}\n\n"
                return
            job.wait_for_events(seq, 1.5)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
    )
