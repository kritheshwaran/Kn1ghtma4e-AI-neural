from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GameState(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    fen: str
    turn: Literal["white", "black"]
    is_check: bool
    status: Literal["in_progress", "checkmate", "draw"]
    result: Optional[str] = None
    termination: Optional[str] = None


class LegalMovesRequest(BaseModel):
    fen: str = Field(min_length=1, max_length=120)


class LegalMove(BaseModel):
    uci: str
    san: str
    from_square: str
    to_square: str
    promotion: Optional[str] = None


class LegalMovesResponse(BaseModel):
    fen: str
    count: int
    moves: List[LegalMove]


class MoveRequest(BaseModel):
    fen: str = Field(min_length=1, max_length=120)
    from_square: str = Field(min_length=2, max_length=2, examples=["e2"])
    to_square: str = Field(min_length=2, max_length=2, examples=["e4"])
    promotion: Optional[Literal["q", "r", "b", "n"]] = None


class MoveResponse(BaseModel):
    uci: str
    san: str
    state: GameState
class MovePredictionRequest(BaseModel):
    fen: str = Field(min_length=1, max_length=120)
    top_k: int = Field(default=5, ge=1, le=20)
    use_tactics: bool = Field(
        default=False,
        description="EXPERIMENTAL. True enables the tactical layer, which can override the "
        "personal model. Default False: the personalised model alone decides.",
    )
    tolerance: float = Field(
        default=0.5,
        ge=0.0,
        le=20.0,
        description="Pawns a move may lose versus the best alternative before it is "
        "treated as a tactical error. Ignored when use_tactics is false.",
    )


    sample: bool = Field(
        default=False,
        description="OPTIONAL. true = play a move drawn from the model's probabilities (more human variety) "
        "instead of always the most likely one. The drawn move is returned first and flagged 'sampled'.",
    )
    temperature: float = Field(default=1.0, ge=0.1, le=3.0, description="Sampling temperature (only with sample=true).")
    moves: Optional[List[str]] = Field(
        default=None, max_length=700,
        description="OPTIONAL. UCI moves played from the standard start position up to `fen`. "
        "History-aware models use it (e.g. the opponent's last move). Ignored when it does "
        "not end at `fen`.",
    )

    @field_validator("moves")
    @classmethod
    def _uci_moves(cls, value):
        if value is None:
            return value
        import re
        for m in value:
            if not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", m):
                raise ValueError(f"not a UCI move: {m!r}")
        return value


class PredictedMove(BaseModel):
    uci: str
    san: str
    probability: float = Field(ge=0.0, le=1.0)
    source: Optional[Literal["model", "ranker", "neural", "tactics_fallback", "fallback_unlearned"]] = None
    tactical_score: Optional[float] = None
    is_check: Optional[bool] = None
    is_capture: Optional[bool] = None
    flags: List[str] = Field(default_factory=list)


class MovePredictionResponse(BaseModel):
    fen: str
    count: int
    model_name: str
    predictions: List[PredictedMove]
    tactics_applied: bool = False
    fallback_used: bool = False
    model_candidates: int = 0
    legal_moves: int = 0
    flags: List[str] = Field(default_factory=list)
    engine: Optional[str] = None
    history_used: bool = False


class ModelInfoResponse(BaseModel):
    model_name: str
    estimator: str
    classes: int
    feature_size: int
    username: Optional[str] = None
    runtime_scikit_learn: str
    file: str
    engine: Optional[str] = None
    ranker_file: Optional[str] = None
