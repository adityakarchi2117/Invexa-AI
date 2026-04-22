"""
SQLAlchemy ORM models for the Invoice Processing System.

Defines the database schema for invoices, fraud detection results,
expense classifications, and processing logs.
"""

import datetime
from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime,
    Boolean, JSON, ForeignKey, create_engine
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


class Invoice(Base):
    """
    Stores extracted invoice data and metadata.

    Each row represents a single processed invoice with its
    extracted fields, classification, and embedding reference.
    """
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # --- Core Extracted Fields ---
    invoice_number = Column(String(100), index=True, nullable=True)
    vendor_name = Column(String(255), index=True, nullable=True)
    gst_number = Column(String(20), nullable=True)
    invoice_date = Column(String(50), nullable=True)
    due_date = Column(String(50), nullable=True)

    # --- Financial Fields ---
    subtotal = Column(Float, nullable=True)
    tax_amount = Column(Float, nullable=True)
    cgst = Column(Float, nullable=True)
    sgst = Column(Float, nullable=True)
    igst = Column(Float, nullable=True)
    total_amount = Column(Float, nullable=True)
    currency = Column(String(10), default="INR")

    # --- Classification ---
    expense_category = Column(String(100), nullable=True)
    category_confidence = Column(Float, nullable=True)

    # --- Document Metadata ---
    file_name = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=True)
    raw_text = Column(Text, nullable=True)
    extracted_json = Column(JSON, nullable=True)

    # --- Processing Metadata ---
    ocr_confidence = Column(Float, nullable=True)
    processing_time_ms = Column(Integer, nullable=True)
    ocr_engine_used = Column(String(50), nullable=True)
    page_count = Column(Integer, default=1)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow,
    )

    # --- Embedding Reference ---
    embedding_id = Column(String(100), nullable=True)

    # --- Source Type ---
    source_type = Column(String(50), default="upload")  # upload, csv, bulk

    # --- Extraction Quality ---
    confidence_score = Column(Float, nullable=True)
    human_reviewed = Column(Boolean, default=False)

    # --- Relationships ---
    fraud_result = relationship(
        "FraudResult",
        back_populates="invoice",
        uselist=False,
        cascade="all, delete-orphan",
    )

    def to_dict(self):
        """Convert model instance to dictionary for API responses."""
        return {
            "id": self.id,
            "invoice_number": self.invoice_number,
            "vendor_name": self.vendor_name,
            "gst_number": self.gst_number,
            "invoice_date": self.invoice_date,
            "due_date": self.due_date,
            "subtotal": self.subtotal,
            "tax_amount": self.tax_amount,
            "cgst": self.cgst,
            "sgst": self.sgst,
            "igst": self.igst,
            "total_amount": self.total_amount,
            "currency": self.currency,
            "expense_category": self.expense_category,
            "category_confidence": self.category_confidence,
            "file_name": self.file_name,
            "raw_text": self.raw_text,
            "ocr_confidence": self.ocr_confidence,
            "processing_time_ms": self.processing_time_ms,
            "ocr_engine_used": self.ocr_engine_used,
            "page_count": self.page_count,
            "source_type": self.source_type,
            "confidence_score": self.confidence_score,
            "human_reviewed": self.human_reviewed,
            "created_at": str(self.created_at) if self.created_at else None,
            "fraud_result": self.fraud_result.to_dict() if self.fraud_result else None,
        }


class FraudResult(Base):
    """
    Stores fraud detection results for each invoice.

    Contains the overall fraud score, individual flag details,
    and any explanatory notes produced by the fraud pipeline.
    """
    __tablename__ = "fraud_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    invoice_id = Column(
        Integer,
        ForeignKey("invoices.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )

    # --- Fraud Scores ---
    fraud_score = Column(Float, default=0.0)
    duplicate_score = Column(Float, default=0.0)
    gst_validity_score = Column(Float, default=0.0)
    amount_mismatch_score = Column(Float, default=0.0)
    vendor_anomaly_score = Column(Float, default=0.0)
    autoencoder_score = Column(Float, default=0.0)

    # --- Flags ---
    is_duplicate = Column(Boolean, default=False)
    is_suspicious_vendor = Column(Boolean, default=False)
    has_amount_mismatch = Column(Boolean, default=False)
    is_anomaly = Column(Boolean, default=False)

    # --- Details ---
    duplicate_of_invoice_id = Column(Integer, nullable=True)
    flags_detail = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True)

    # --- Metadata ---
    checked_at = Column(DateTime, default=datetime.datetime.utcnow)

    # --- Relationships ---
    invoice = relationship("Invoice", back_populates="fraud_result")

    def to_dict(self):
        """Convert model instance to dictionary for API responses."""
        return {
            "id": self.id,
            "invoice_id": self.invoice_id,
            "fraud_score": self.fraud_score,
            "duplicate_score": self.duplicate_score,
            "gst_validity_score": self.gst_validity_score,
            "amount_mismatch_score": self.amount_mismatch_score,
            "vendor_anomaly_score": self.vendor_anomaly_score,
            "autoencoder_score": self.autoencoder_score,
            "is_duplicate": self.is_duplicate,
            "is_suspicious_vendor": self.is_suspicious_vendor,
            "has_amount_mismatch": self.has_amount_mismatch,
            "is_anomaly": self.is_anomaly,
            "duplicate_of_invoice_id": self.duplicate_of_invoice_id,
            "flags_detail": self.flags_detail,
            "notes": self.notes,
            "checked_at": str(self.checked_at) if self.checked_at else None,
        }


class ProcessingLog(Base):
    """
    Stores processing logs for audit trail and performance tracking.
    """
    __tablename__ = "processing_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    invoice_id = Column(Integer, nullable=True)
    action = Column(String(100), nullable=False)
    status = Column(String(50), nullable=False)  # success, error, warning
    details = Column(Text, nullable=True)
    processing_time_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "invoice_id": self.invoice_id,
            "action": self.action,
            "status": self.status,
            "details": self.details,
            "processing_time_ms": self.processing_time_ms,
            "created_at": str(self.created_at) if self.created_at else None,
        }
