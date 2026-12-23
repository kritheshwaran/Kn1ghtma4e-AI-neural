"""Personalized AI models (Krith 700 and Krith 1500).

Only the model registry exists so far. No model has been trained, so every
model is reported as unavailable.
"""

from app.ai.registry import MODEL_LABEL_NOTE, list_models

__all__ = ["MODEL_LABEL_NOTE", "list_models"]
