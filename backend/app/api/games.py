from fastapi import APIRouter, HTTPException, status

from app.chess_service import (
    IllegalMoveError,
    InvalidFenError,
    apply_move,
    list_legal_moves,
    new_game,
)
from app.schemas.game import (
    GameState,
    LegalMovesRequest,
    LegalMovesResponse,
    MoveRequest,
    MoveResponse,
)

router = APIRouter(prefix="/games", tags=["games"])


@router.post("/new", response_model=GameState)
def create_new_game() -> GameState:
    """Return the starting position. Games are not stored server-side yet."""
    return GameState.model_validate(new_game())


@router.post("/legal-moves", response_model=LegalMovesResponse)
def legal_moves(request: LegalMovesRequest) -> LegalMovesResponse:
    """List every legal move for the side to move in the given FEN."""
    try:
        moves = list_legal_moves(request.fen)
    except InvalidFenError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return LegalMovesResponse(fen=request.fen, count=len(moves), moves=moves)


@router.post("/move", response_model=MoveResponse)
def make_move(request: MoveRequest) -> MoveResponse:
    """Validate a move against the rules of chess and return the new position."""
    try:
        applied = apply_move(
            request.fen,
            request.from_square,
            request.to_square,
            request.promotion,
        )
    except InvalidFenError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except IllegalMoveError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return MoveResponse(
        uci=applied.uci,
        san=applied.san,
        state=GameState.model_validate(applied.state),
    )


@router.post("/import/chesscom", status_code=status.HTTP_501_NOT_IMPLEMENTED)
def import_chesscom_games() -> None:
    """Placeholder for Chess.com import. Intentionally not implemented yet."""
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Chess.com game import is not implemented yet.",
    )
