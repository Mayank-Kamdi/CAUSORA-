"""SQLite persistence repository for incidents, investigations, and evaluation runs."""

from src.database.db import DEFAULT_DB_PATH, CausoraDatabase

__all__ = [
    "CausoraDatabase",
    "DEFAULT_DB_PATH",
]
