from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


def make_engine(url=None):
    url = url or settings.database_url
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    # Hosted Postgres (Railway, Neon, ...) restarts and drops idle connections.
    # pool_pre_ping checks a pooled connection before handing it out and replaces
    # dead ones; pool_recycle retires connections before the host kills them.
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=5,
        max_overflow=5,
    )


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)
