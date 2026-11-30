import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text

from backend.app.db.session import engine


try:
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT current_database(), current_user")
        )
        database, user = result.fetchone()

        print("Database connection: SUCCESS")
        print("Database:", database)
        print("User:", user)

except Exception as error:
    print("Database connection: FAILED")
    print(type(error).__name__, error)