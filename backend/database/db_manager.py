"""
Database Manager — handles session lifecycle, CRUD operations,
and provides a clean interface for the rest of the application.

All methods that return ORM objects convert to dicts inside the
session context to avoid DetachedInstanceError.
"""

from typing import Optional, List, Dict, Any
from sqlalchemy import case, create_engine, event as sa_event, func
from sqlalchemy.orm import sessionmaker, Session, joinedload
from loguru import logger

from backend.database.models import Base, Invoice, FraudResult, ProcessingLog
import config


class DatabaseManager:
    """
    Centralized database access layer.

    Usage:
        db = DatabaseManager()
        db.init_db()
        invoice_dict = db.add_invoice({...})
    """

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or config.DATABASE_URL
        is_sqlite = "sqlite" in self.database_url
        self.engine = create_engine(
            self.database_url,
            echo=False,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False, "timeout": 30}
            if is_sqlite else {},
        )
        if is_sqlite:
            @sa_event.listens_for(self.engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn, _conn_record):
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
                cur.execute("PRAGMA busy_timeout=5000;")
                cur.execute("PRAGMA cache_size=-32000;")
                cur.execute("PRAGMA temp_store=MEMORY;")
                cur.close()
        self.SessionLocal = sessionmaker(
            bind=self.engine, autocommit=False, autoflush=False
        )

    def init_db(self):
        """Create all tables if they don't exist."""
        Base.metadata.create_all(bind=self.engine)
        logger.info("Database tables initialized.")

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    # ============================
    # Invoice CRUD
    # ============================

    def add_invoice(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a new invoice record and return its dict representation."""
        with self.get_session() as session:
            invoice = Invoice(**data)
            session.add(invoice)
            session.commit()
            session.refresh(invoice)
            logger.info(f"Invoice #{invoice.id} added: {invoice.file_name}")
            result = self._invoice_to_dict(invoice)
            return result

    def add_invoices_batch(self, data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Insert multiple invoices in a single transaction."""
        with self.get_session() as session:
            invoices = [Invoice(**data) for data in data_list]
            session.add_all(invoices)
            session.commit()
            for inv in invoices:
                session.refresh(inv)
            logger.info(f"Batch inserted {len(invoices)} invoices.")
            return [self._invoice_to_dict(inv) for inv in invoices]

    def get_invoice(self, invoice_id: int) -> Optional[Dict[str, Any]]:
        """Fetch a single invoice by ID as a dict."""
        with self.get_session() as session:
            invoice = (
                session.query(Invoice)
                .options(joinedload(Invoice.fraud_result))
                .filter(Invoice.id == invoice_id)
                .first()
            )
            if invoice:
                return self._invoice_to_dict(invoice)
            return None

    def get_all_invoices(self, limit: int = 500) -> List[Dict[str, Any]]:
        """Fetch all invoices as dicts, most recent first."""
        with self.get_session() as session:
            invoices = (
                session.query(Invoice)
                .options(joinedload(Invoice.fraud_result))
                .order_by(Invoice.created_at.desc())
                .limit(limit)
                .all()
            )
            return [self._invoice_to_dict(inv) for inv in invoices]

    def update_invoice(self, invoice_id: int, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Update an existing invoice by ID."""
        with self.get_session() as session:
            invoice = session.query(Invoice).filter(Invoice.id == invoice_id).first()
            if invoice:
                for key, value in data.items():
                    if hasattr(invoice, key):
                        setattr(invoice, key, value)
                session.commit()
                session.refresh(invoice)
                logger.info(f"Invoice #{invoice_id} updated.")
                return self._invoice_to_dict(invoice)
            return None

    def delete_invoice(self, invoice_id: int) -> bool:
        """Delete an invoice by ID."""
        with self.get_session() as session:
            invoice = session.query(Invoice).filter(Invoice.id == invoice_id).first()
            if invoice:
                session.delete(invoice)
                session.commit()
                logger.info(f"Invoice #{invoice_id} deleted.")
                return True
            return False

    def search_invoices(
        self,
        vendor_name: Optional[str] = None,
        min_amount: Optional[float] = None,
        max_amount: Optional[float] = None,
        category: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search invoices with optional filters, returns dicts."""
        with self.get_session() as session:
            query = session.query(Invoice).options(joinedload(Invoice.fraud_result))
            if vendor_name:
                query = query.filter(
                    Invoice.vendor_name.ilike(f"%{vendor_name}%")
                )
            if min_amount is not None:
                query = query.filter(Invoice.total_amount >= min_amount)
            if max_amount is not None:
                query = query.filter(Invoice.total_amount <= max_amount)
            if category:
                query = query.filter(Invoice.expense_category == category)
            if start_date:
                query = query.filter(Invoice.invoice_date >= start_date)
            if end_date:
                query = query.filter(Invoice.invoice_date <= end_date)
            if source_type:
                query = query.filter(Invoice.source_type == source_type)
            invoices = query.order_by(Invoice.created_at.desc()).all()
            return [self._invoice_to_dict(inv) for inv in invoices]

    # ============================
    # Fraud Result CRUD
    # ============================

    def add_fraud_result(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a fraud detection result."""
        with self.get_session() as session:
            result = FraudResult(**data)
            session.add(result)
            session.commit()
            session.refresh(result)
            logger.info(
                f"Fraud result for invoice #{result.invoice_id}: "
                f"score={result.fraud_score:.2f}"
            )
            return self._fraud_to_dict(result)

    def get_fraud_result(self, invoice_id: int) -> Optional[Dict[str, Any]]:
        """Fetch fraud result for a specific invoice."""
        with self.get_session() as session:
            result = (
                session.query(FraudResult)
                .filter(FraudResult.invoice_id == invoice_id)
                .first()
            )
            if result:
                return self._fraud_to_dict(result)
            return None

    def get_flagged_invoices(self, min_score: float = 0.4) -> List[Dict]:
        """Get all invoices with fraud score above threshold."""
        with self.get_session() as session:
            results = (
                session.query(Invoice, FraudResult)
                .join(FraudResult, Invoice.id == FraudResult.invoice_id)
                .filter(FraudResult.fraud_score >= min_score)
                .order_by(FraudResult.fraud_score.desc())
                .all()
            )
            return [
                {**self._invoice_to_dict(inv, include_fraud=False), "fraud": self._fraud_to_dict(fr)}
                for inv, fr in results
            ]

    # ============================
    # Processing Logs
    # ============================

    def add_log(
        self,
        action: str,
        status: str,
        details: Optional[str] = None,
        invoice_id: Optional[int] = None,
        processing_time_ms: Optional[int] = None,
    ):
        """Add a processing log entry."""
        with self.get_session() as session:
            log = ProcessingLog(
                invoice_id=invoice_id,
                action=action,
                status=status,
                details=details,
                processing_time_ms=processing_time_ms,
            )
            session.add(log)
            session.commit()

    def get_recent_logs(self, limit: int = 100) -> List[Dict]:
        """Get recent processing logs."""
        with self.get_session() as session:
            logs = (
                session.query(ProcessingLog)
                .order_by(ProcessingLog.created_at.desc())
                .limit(limit)
                .all()
            )
            return [log.to_dict() for log in logs]

    # ============================
    # Analytics Queries
    # ============================

    def get_spending_by_category(self) -> List[Dict]:
        """Aggregate total spending per expense category."""
        with self.get_session() as session:
            results = (
                session.query(
                    Invoice.expense_category,
                    func.sum(Invoice.total_amount).label("total"),
                    func.count(Invoice.id).label("count"),
                )
                .filter(Invoice.expense_category.isnot(None))
                .group_by(Invoice.expense_category)
                .all()
            )
            return [
                {"category": r[0], "total": float(r[1] or 0), "count": r[2]}
                for r in results
            ]

    def get_spending_by_vendor(self, top_n: int = 10) -> List[Dict]:
        """Aggregate total spending per vendor."""
        with self.get_session() as session:
            results = (
                session.query(
                    Invoice.vendor_name,
                    func.sum(Invoice.total_amount).label("total"),
                    func.count(Invoice.id).label("count"),
                )
                .filter(Invoice.vendor_name.isnot(None))
                .group_by(Invoice.vendor_name)
                .order_by(func.sum(Invoice.total_amount).desc())
                .limit(top_n)
                .all()
            )
            return [
                {"vendor": r[0], "total": float(r[1] or 0), "count": r[2]}
                for r in results
            ]

    def get_monthly_spending(self) -> List[Dict]:
        """Aggregate spending by month (requires invoice_date)."""
        with self.get_session() as session:
            invoices = (
                session.query(Invoice.invoice_date, Invoice.total_amount)
                .filter(Invoice.total_amount.isnot(None))
                .all()
            )
            monthly = {}
            for date_str, amount in invoices:
                if date_str and len(date_str) >= 7:
                    month_key = date_str[:7]
                    monthly[month_key] = monthly.get(month_key, 0) + (amount or 0)
            return [
                {"month": k, "total": v}
                for k, v in sorted(monthly.items())
            ]

    def get_summary_stats(self) -> Dict[str, Any]:
        """High-level summary statistics using 2 consolidated SQL queries (was 7)."""
        with self.get_session() as session:
            inv_row = session.query(
                func.count(Invoice.id),
                func.sum(Invoice.total_amount),
                func.avg(Invoice.total_amount),
                func.avg(Invoice.ocr_confidence),
                func.avg(Invoice.processing_time_ms),
            ).one()
            fr_row = session.query(
                func.sum(case((FraudResult.fraud_score >= config.FRAUD_SCORE_MEDIUM_THRESHOLD, 1), else_=0)),
                func.sum(case((FraudResult.fraud_score >= config.FRAUD_SCORE_HIGH_THRESHOLD, 1), else_=0)),
            ).one()
            return {
                "total_invoices": int(inv_row[0] or 0),
                "total_amount": round(float(inv_row[1] or 0), 2),
                "average_amount": round(float(inv_row[2] or 0), 2),
                "avg_ocr_confidence": round(float(inv_row[3] or 0), 3),
                "avg_processing_time_ms": round(float(inv_row[4] or 0), 0),
                "flagged_count": int(fr_row[0] or 0),
                "high_risk_count": int(fr_row[1] or 0),
            }

    def get_performance_metrics(self) -> Dict[str, Any]:
        """System performance metrics for evaluation."""
        with self.get_session() as session:
            total = session.query(func.count(Invoice.id)).scalar() or 0
            avg_conf = session.query(func.avg(Invoice.ocr_confidence)).scalar() or 0
            avg_time = session.query(func.avg(Invoice.processing_time_ms)).scalar() or 0

            # Field extraction success rates
            inv_num_filled = session.query(func.count(Invoice.id)).filter(
                Invoice.invoice_number.isnot(None)
            ).scalar() or 0
            vendor_filled = session.query(func.count(Invoice.id)).filter(
                Invoice.vendor_name.isnot(None)
            ).scalar() or 0
            amount_filled = session.query(func.count(Invoice.id)).filter(
                Invoice.total_amount.isnot(None)
            ).scalar() or 0
            date_filled = session.query(func.count(Invoice.id)).filter(
                Invoice.invoice_date.isnot(None)
            ).scalar() or 0
            gst_filled = session.query(func.count(Invoice.id)).filter(
                Invoice.gst_number.isnot(None)
            ).scalar() or 0

            # Fraud detection stats
            fraud_checked = session.query(func.count(FraudResult.id)).scalar() or 0
            true_flags = session.query(func.count(FraudResult.id)).filter(
                FraudResult.fraud_score >= config.FRAUD_SCORE_MEDIUM_THRESHOLD
            ).scalar() or 0

            return {
                "total_processed": total,
                "avg_ocr_confidence": round(float(avg_conf) * 100, 1),
                "avg_processing_time_ms": round(float(avg_time), 0),
                "field_extraction_rates": {
                    "invoice_number": round(inv_num_filled / max(total, 1) * 100, 1),
                    "vendor_name": round(vendor_filled / max(total, 1) * 100, 1),
                    "total_amount": round(amount_filled / max(total, 1) * 100, 1),
                    "invoice_date": round(date_filled / max(total, 1) * 100, 1),
                    "gst_number": round(gst_filled / max(total, 1) * 100, 1),
                },
                "fraud_detection": {
                    "total_checked": fraud_checked,
                    "flagged": true_flags,
                    "flag_rate": round(true_flags / max(fraud_checked, 1) * 100, 1),
                },
            }

    # ============================
    # Serialization Helpers
    # ============================

    @staticmethod
    def _invoice_to_dict(invoice: Invoice, include_fraud: bool = True) -> Dict[str, Any]:
        """Convert an Invoice ORM object to a plain dict inside the session."""
        d = {
            "id": invoice.id,
            "invoice_number": invoice.invoice_number,
            "vendor_name": invoice.vendor_name,
            "gst_number": invoice.gst_number,
            "invoice_date": invoice.invoice_date,
            "due_date": invoice.due_date,
            "subtotal": invoice.subtotal,
            "tax_amount": invoice.tax_amount,
            "cgst": invoice.cgst,
            "sgst": invoice.sgst,
            "igst": invoice.igst,
            "total_amount": invoice.total_amount,
            "currency": invoice.currency,
            "expense_category": invoice.expense_category,
            "category_confidence": invoice.category_confidence,
            "file_name": invoice.file_name,
            "raw_text": invoice.raw_text,
            "extracted_json": invoice.extracted_json,
            "ocr_confidence": invoice.ocr_confidence,
            "processing_time_ms": invoice.processing_time_ms,
            "source_type": invoice.source_type,
            "confidence_score": invoice.confidence_score,
            "human_reviewed": invoice.human_reviewed,
            "page_count": invoice.page_count,
            "created_at": str(invoice.created_at) if invoice.created_at else None,
        }
        if include_fraud:
            try:
                fr = invoice.fraud_result
                d["fraud_result"] = DatabaseManager._fraud_to_dict(fr) if fr else None
            except Exception:
                d["fraud_result"] = None
        return d

    @staticmethod
    def _fraud_to_dict(fr: FraudResult) -> Dict[str, Any]:
        """Convert a FraudResult ORM object to a plain dict."""
        return {
            "id": fr.id,
            "invoice_id": fr.invoice_id,
            "fraud_score": fr.fraud_score,
            "duplicate_score": fr.duplicate_score,
            "gst_validity_score": fr.gst_validity_score,
            "amount_mismatch_score": fr.amount_mismatch_score,
            "vendor_anomaly_score": fr.vendor_anomaly_score,
            "autoencoder_score": fr.autoencoder_score,
            "is_duplicate": fr.is_duplicate,
            "is_suspicious_vendor": fr.is_suspicious_vendor,
            "has_amount_mismatch": fr.has_amount_mismatch,
            "is_anomaly": fr.is_anomaly,
            "duplicate_of_invoice_id": fr.duplicate_of_invoice_id,
            "flags_detail": fr.flags_detail,
            "notes": fr.notes,
            "checked_at": str(fr.checked_at) if fr.checked_at else None,
        }
