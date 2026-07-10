"""Regression tests for AsyncSession lazy-loading of ``Show.seasons``.

``ShowSchema`` declares a required ``seasons`` field, so every
``ShowSchema.model_validate(db_obj)`` call touches ``db_obj.seasons``. Under an
``AsyncSession`` an unloaded relationship cannot be lazy-loaded from the
implicit (non-greenlet) context pydantic validates in, and SQLAlchemy raises
``MissingGreenlet``, which pydantic re-raises as a ``ValidationError``.

Every test below drives the repository from a *fresh* session so the show is
not already present in the identity map with ``seasons`` populated. That is the
condition under which the production code failed.

``MovieSchema`` has no relationship fields, which is why the movie paths never
broke; they are covered here to prevent a regression from the fix.
"""

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from media_manager.exceptions import NotFoundError
from media_manager.movies.repository import MovieRepository
from media_manager.movies.schemas import Movie as MovieSchema
from media_manager.tv.repository import TvRepository
from media_manager.tv.schemas import Show as ShowSchema
from tests.conftest import build_movie, build_show


@pytest.fixture
async def seeded_show(
    session_factory: async_sessionmaker[AsyncSession],
) -> ShowSchema:
    show = build_show()
    async with session_factory() as session:
        await TvRepository(session).save_show(show)
    return show


@pytest.fixture
async def seeded_movie(
    session_factory: async_sessionmaker[AsyncSession],
) -> MovieSchema:
    movie = build_movie()
    async with session_factory() as session:
        await MovieRepository(session).save_movie(movie)
    return movie


def assert_fully_loaded(show: ShowSchema) -> None:
    """The whole show tree must be materialised, not just the ``seasons`` list."""
    assert len(show.seasons) == 2
    for season in sorted(show.seasons, key=lambda s: s.number):
        assert len(season.episodes) == 3


class TestUpdateShowAttributes:
    async def test_returns_eagerly_loaded_show_when_attributes_change(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        async with session_factory() as session:
            updated = await TvRepository(session).update_show_attributes(
                show_id=seeded_show.id, name="Renamed Show"
            )

        assert updated.name == "Renamed Show"
        assert_fully_loaded(updated)

    async def test_returns_eagerly_loaded_show_when_nothing_changes(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        """The no-op branch skips the commit/refresh and must still validate."""
        async with session_factory() as session:
            updated = await TvRepository(session).update_show_attributes(
                show_id=seeded_show.id, name=seeded_show.name
            )

        assert updated.name == seeded_show.name
        assert_fully_loaded(updated)

    async def test_change_is_persisted(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        async with session_factory() as session:
            await TvRepository(session).update_show_attributes(
                show_id=seeded_show.id, name="Persisted Name", ended=True
            )

        async with session_factory() as session:
            reloaded = await TvRepository(session).get_show_by_id(seeded_show.id)

        assert reloaded.name == "Persisted Name"
        assert reloaded.ended is True
        assert_fully_loaded(reloaded)

    async def test_raises_not_found_for_unknown_show(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        missing = build_show().id
        async with session_factory() as session:
            with pytest.raises(NotFoundError):
                await TvRepository(session).update_show_attributes(
                    show_id=missing, name="Nope"
                )


class TestSaveShowUpdatePath:
    async def test_updating_existing_show_returns_eagerly_loaded_show(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        """``save_show`` routes existing shows through ``save_media_base``."""
        seeded_show.name = "Updated Via Save"

        async with session_factory() as session:
            saved = await TvRepository(session).save_show(seeded_show)

        assert saved.name == "Updated Via Save"
        assert_fully_loaded(saved)


class TestInheritedBaseReads:
    async def test_get_by_id_eagerly_loads_seasons(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        async with session_factory() as session:
            show = await TvRepository(session).get_by_id(seeded_show.id)

        assert_fully_loaded(show)

    async def test_get_by_external_id_eagerly_loads_seasons(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        """Backs ``BaseMetadataService.check_if_exists`` for shows."""
        async with session_factory() as session:
            show = await TvRepository(session).get_by_external_id(
                external_id=seeded_show.external_id, metadata_provider="tmdb"
            )

        assert_fully_loaded(show)

    async def test_get_all_eagerly_loads_seasons(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_show: ShowSchema,
    ) -> None:
        """Backs ``BaseService.get_all_media`` for shows."""
        async with session_factory() as session:
            shows = await TvRepository(session).get_all()

        assert [show.id for show in shows] == [seeded_show.id]
        assert_fully_loaded(shows[0])


class TestMovieRepositoryUnaffected:
    async def test_update_movie_attributes(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_movie: MovieSchema,
    ) -> None:
        async with session_factory() as session:
            updated = await MovieRepository(session).update_movie_attributes(
                movie_id=seeded_movie.id, name="Renamed Movie", year=1999
            )

        assert updated.name == "Renamed Movie"
        assert updated.year == 1999

    async def test_update_movie_attributes_no_op(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_movie: MovieSchema,
    ) -> None:
        async with session_factory() as session:
            updated = await MovieRepository(session).update_movie_attributes(
                movie_id=seeded_movie.id, name=seeded_movie.name
            )

        assert updated.name == seeded_movie.name

    async def test_get_all_movies(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        seeded_movie: MovieSchema,
    ) -> None:
        async with session_factory() as session:
            movies = await MovieRepository(session).get_all()

        assert [movie.name for movie in movies] == [seeded_movie.name]
