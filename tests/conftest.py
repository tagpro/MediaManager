"""Shared fixtures for the repository test-suite.

The tests run against an in-memory SQLite database driven by ``aiosqlite``.
The bugs these tests guard against are ``AsyncSession`` lazy-loading errors,
which are raised by SQLAlchemy's async layer regardless of dialect, so SQLite
reproduces them faithfully while keeping the suite dependency-free.
"""

import uuid
from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from media_manager.database import Base
from media_manager.movies import models as movie_models
from media_manager.movies.schemas import Movie as MovieSchema
from media_manager.movies.schemas import MovieId
from media_manager.notification import models as notification_models
from media_manager.tv import models as tv_models
from media_manager.tv.schemas import Episode as EpisodeSchema
from media_manager.tv.schemas import EpisodeId, SeasonId, ShowId
from media_manager.tv.schemas import Season as SeasonSchema
from media_manager.tv.schemas import Show as ShowSchema

# Importing the model modules is what registers their tables on ``Base.metadata``;
# binding them here keeps the imports from looking unused. Note that the indexer
# models are deliberately not imported: they use a PostgreSQL-only ARRAY column.
_MODEL_MODULES = (movie_models, notification_models, tv_models)


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
def session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Mirrors the production sessionmaker, notably ``expire_on_commit=False``."""
    return async_sessionmaker(engine, expire_on_commit=False)


def build_show(
    name: str = "Test Show",
    external_id: int = 1234,
    seasons: int = 2,
    episodes_per_season: int = 3,
) -> ShowSchema:
    return ShowSchema(
        id=ShowId(uuid.uuid4()),
        name=name,
        overview="An overview",
        year=2020,
        external_id=external_id,
        metadata_provider="tmdb",
        seasons=[
            SeasonSchema(
                id=SeasonId(uuid.uuid4()),
                number=season_number,
                name=f"Season {season_number}",
                overview=f"Overview of season {season_number}",
                external_id=season_number,
                episodes=[
                    EpisodeSchema(
                        id=EpisodeId(uuid.uuid4()),
                        number=episode_number,
                        external_id=episode_number,
                        title=f"S{season_number}E{episode_number}",
                    )
                    for episode_number in range(1, episodes_per_season + 1)
                ],
            )
            for season_number in range(1, seasons + 1)
        ],
    )


def build_movie(name: str = "Test Movie", external_id: int = 5678) -> MovieSchema:
    return MovieSchema(
        id=MovieId(uuid.uuid4()),
        name=name,
        overview="An overview",
        year=2020,
        external_id=external_id,
        metadata_provider="tmdb",
    )
