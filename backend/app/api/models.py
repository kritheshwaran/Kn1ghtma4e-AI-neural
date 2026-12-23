from fastapi import APIRouter

from app.ai import MODEL_LABEL_NOTE, list_models
from app.schemas.model_info import ModelListResponse

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
def get_models() -> ModelListResponse:
    """List the personal AI models and whether each one is usable."""
    return ModelListResponse(note=MODEL_LABEL_NOTE, models=list_models())
