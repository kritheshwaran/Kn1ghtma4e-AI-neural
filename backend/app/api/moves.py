import logging

from fastapi import APIRouter, HTTPException, status

from app.ai.predictor import (
    MODEL_NAME,
    InvalidPositionError,
    ModelLoadError,
    ModelNotFoundError,
    get_model_info,
    predict_moves_detailed,
)
from app.schemas.game import (
    ModelInfoResponse,
    MovePredictionRequest,
    MovePredictionResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/moves", tags=["moves"])


@router.post("/predict", response_model=MovePredictionResponse)
def predict_chess_moves(request: MovePredictionRequest):
    """Predict the next move for the side to move.

    422: the FEN is malformed or the position is illegal.
    503: the model file is missing or cannot be loaded.
    """
    try:
        result = predict_moves_detailed(
            request.fen,
            request.top_k,
            use_tactics=request.use_tactics,
            tolerance=request.tolerance,
            moves=request.moves,
            sample=request.sample,
            temperature=request.temperature,
        )
    except InvalidPositionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except (ModelNotFoundError, ModelLoadError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
    except Exception:
        logger.exception("Unexpected error while predicting moves")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        )

    return MovePredictionResponse(
        fen=request.fen,
        count=len(result.predictions),
        model_name=MODEL_NAME,
        predictions=result.predictions,
        tactics_applied=result.tactics_applied,
        fallback_used=result.fallback_used,
        model_candidates=result.model_candidates,
        legal_moves=result.legal_moves,
        flags=result.flags,
        engine=result.engine,
        history_used=result.history_used,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    """Describe the loaded Krith 700 model (classes, estimator, versions)."""
    try:
        return ModelInfoResponse(**get_model_info())
    except (ModelNotFoundError, ModelLoadError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )
