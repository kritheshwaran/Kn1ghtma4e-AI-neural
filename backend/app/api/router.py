from fastapi import APIRouter

from app.api import games, health, models, moves

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(games.router)
api_router.include_router(models.router)
api_router.include_router(moves.router)