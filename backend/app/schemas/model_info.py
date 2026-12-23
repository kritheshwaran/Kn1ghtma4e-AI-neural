from typing import List

from pydantic import BaseModel


class PersonalModelInfo(BaseModel):
    id: str
    name: str
    description: str
    training_data: str
    status: str  # "unavailable" until a trained model exists
    available: bool


class ModelListResponse(BaseModel):
    note: str
    models: List[PersonalModelInfo]
