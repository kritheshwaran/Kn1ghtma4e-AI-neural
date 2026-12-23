"""ORM models.

Only the table needed for the upcoming game import feature is defined.
"""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Game(Base):
    """A single imported chess game."""

    __tablename__ = "games"
    __table_args__ = (UniqueConstraint("source", "external_id", name="uq_games_source_external_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(32), default="chesscom")
    external_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    white: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    black: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    result: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    pgn: Mapped[str] = mapped_column(Text)
    played_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
