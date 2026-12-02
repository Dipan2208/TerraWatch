
import os

import pytest
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Load test configuration before importing application settings.
load_dotenv(".env.test", override=True)

from backend.app.db.base import Base
from backend.app.db.models import PredictionRun, RainfallPrediction


@pytest.fixture(scope="session")
def test_engine():
    """Create an engine only for the dedicated test database."""

    from backend.app.core.config import settings

    database_url = settings.DATABASE_URL

    if not database_url:
        raise RuntimeError("Test DATABASE_URL is not configured.")

    if "terrawatch_test" not in database_url:
        raise RuntimeError(
            "Refusing to run tests: DATABASE_URL must target "
            "terrawatch_test."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
    )

    yield engine

    engine.dispose()


@pytest.fixture
def db_session(test_engine):
    """Provide an isolated transaction for each database test."""

    connection = test_engine.connect()
    transaction = connection.begin()

    TestingSessionLocal = sessionmaker(
        bind=connection,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    	join_transaction_mode="create_savepoint",
    )

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
