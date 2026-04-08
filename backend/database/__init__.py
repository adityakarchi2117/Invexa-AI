"""
Database Module — SQLAlchemy ORM models and database manager.

Provides:
  - Invoice model (extracted fields, metadata)
  - FraudResult model (fraud scores, flags)
  - ProcessingLog model (audit trail)
  - DatabaseManager (CRUD, analytics, metrics)
"""

from backend.database.models import Base, Invoice, FraudResult, ProcessingLog
from backend.database.db_manager import DatabaseManager

__all__ = ["Base", "Invoice", "FraudResult", "ProcessingLog", "DatabaseManager"]
