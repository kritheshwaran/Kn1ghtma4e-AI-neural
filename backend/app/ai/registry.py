"""Registry describing the personal AI models.

A model is ``available`` only when trained weights and an inference
implementation exist. Krith 700 has both (models/krith_700/move_model.joblib and
app.ai.predictor). Krith 1500 has neither yet.
"""

from typing import List

MODEL_LABEL_NOTE = (
    "Krith 700 and Krith 1500 are model labels, not guaranteed Elo ratings. "
    "Krith 700 is trained; Krith 1500 is not trained yet."
)

_MODELS = [
    {
        "id": "krith_700",
        "name": "Krith 700",
        "description": "Learns your normal playing style; tactical overrides are disabled by default.",
        "training_data": "All imported games",
        "status": "available",
        "available": True,
    },
    {
        "id": "krith_1500",
        "name": "Krith 1500",
        "description": "Will learn your strongest playing patterns.",
        "training_data": (
            "Selected high-quality games (Brilliant moves, engine evaluation, "
            "centipawn loss, mistakes)"
        ),
        "status": "unavailable",
        "available": False,
    },
]


def list_models() -> List[dict]:
    return [dict(m) for m in _MODELS]
