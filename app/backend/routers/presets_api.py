"""Training preset routes (0.13): backend-owned preset storage.

GET returns the list; PUT replaces it wholesale (the client drafts the
list, the backend owns the file). Shape violations are 422s from the
request schema; semantic problems (duplicate names) are 400s.
"""

from fastapi import APIRouter, HTTPException

from app.backend import presets
from app.backend.schemas import PresetsRequest

router = APIRouter()


@router.get("/presets")
def presets_get() -> dict:
    return {"presets": presets.load_presets()}


@router.put("/presets")
def presets_put(req: PresetsRequest) -> dict:
    try:
        saved = presets.save_presets([p.model_dump() for p in req.presets])
    except presets.PresetsError as e:
        raise HTTPException(400, str(e))
    return {"presets": saved}