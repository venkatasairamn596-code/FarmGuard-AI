"""SQLite connection and schema initialization helpers."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from utilities.exceptions import DatabaseError
from utilities.logger import get_logger

logger = get_logger("farmguard.database")


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Yield a configured SQLite connection and handle commit/rollback."""
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        logger.error("SQLite operation failed on %s: %s", db_path, exc)
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_database(db_path: Path) -> None:
    """Initialize the SQLite database schema and verify connectivity."""
    schema_statements = [
        """
        CREATE TABLE IF NOT EXISTS system_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS farmer_profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            phone TEXT,
            district TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'Uttar Pradesh',
            preferred_language TEXT NOT NULL DEFAULT 'English',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS farms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id INTEGER NOT NULL,
            farm_name TEXT NOT NULL,
            location TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            area_hectares REAL NOT NULL DEFAULT 1.0,
            primary_crop TEXT NOT NULL DEFAULT 'Tomato',
            soil_type TEXT NOT NULL DEFAULT 'Alluvial',
            irrigation_type TEXT NOT NULL DEFAULT 'Drip',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farmer_id) REFERENCES farmer_profiles (id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS crop_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            crop_type TEXT NOT NULL,
            image_name TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            is_healthy INTEGER NOT NULL,
            confidence REAL,
            severity TEXT,
            model_status TEXT NOT NULL,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS weather_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            location TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            humidity_pct REAL NOT NULL,
            rainfall_mm REAL NOT NULL DEFAULT 0.0,
            wind_speed_kmh REAL NOT NULL DEFAULT 0.0,
            condition TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            source TEXT NOT NULL,
            recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS soil_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            nitrogen REAL NOT NULL,
            phosphorus REAL NOT NULL,
            potassium REAL NOT NULL,
            ph REAL NOT NULL,
            moisture_pct REAL NOT NULL,
            temperature_c REAL NOT NULL,
            source_type TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS risk_assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            overall_score REAL NOT NULL,
            category TEXT NOT NULL,
            crop_risk REAL NOT NULL,
            weather_risk REAL NOT NULL,
            soil_risk REAL NOT NULL,
            irrigation_risk REAL NOT NULL,
            top_factors_json TEXT NOT NULL,
            recommendations_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS agricultural_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            alert_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            is_resolved INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS ai_recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farm_id INTEGER,
            query TEXT NOT NULL,
            language TEXT NOT NULL,
            recommendation_text TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            agent_trace_json TEXT NOT NULL,
            llm_mode TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (farm_id) REFERENCES farms (id) ON DELETE SET NULL
        )
        """,
    ]

    with get_connection(db_path) as conn:
        for statement in schema_statements:
            conn.execute(statement)
        conn.execute(
            """
            INSERT OR REPLACE INTO system_metadata (key, value)
            VALUES ('schema_version', '2')
            """
        )
    logger.info("SQLite database initialized at %s (schema v2)", db_path)
