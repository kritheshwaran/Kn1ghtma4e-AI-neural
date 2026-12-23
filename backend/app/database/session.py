"""Lazy SQLAlchemy engine and session helpers.

The engine is created on first use, never at import time, so the API can start
(and serve /api/health) with no database configured or running.
"""

from typing import Generator, Optional

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config.settings import get_settings
from app.database.base import Base

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None


def get_engine() -> Engine:
    """Return the shared engine, creating it on first call.

    Raises:
        RuntimeError: if DATABASE_URL is not configured.
    """
    global _engine, _session_factory
    if _engine is None:
        database_url = get_settings().database_url
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL is not set. Add it to backend/.env to use the database."
            )
        _engine = create_engine(database_url, pool_pre_ping=True)
        _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a database session."""
    get_engine()
    assert _session_factory is not None
    db = _session_factory()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all tables. Not called automatically; migrations (Alembic) will replace this later."""
    # Import models so they are registered on Base.metadata.
    from app.database import models  # noqa: F401

    Base.metadata.create_all(bind=get_engine())
