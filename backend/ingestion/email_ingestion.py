"""
Email Ingestion Pipeline — auto-process invoices received via email.

Scans an IMAP mailbox for unread emails with invoice-like subjects,
downloads PDF/image attachments, and queues them for processing.
"""

import imaplib
import email
from pathlib import Path
from typing import Generator
from loguru import logger

import config


def fetch_invoice_emails(
    host: str = "",
    user: str = "",
    password: str = "",
    folder: str = "INBOX",
) -> Generator[str, None, None]:
    """
    Scan inbox for PDF/image attachments and save for processing.

    Args:
        host: IMAP server hostname (e.g., imap.gmail.com).
        user: Email username / address.
        password: Email password or app-specific password.
        folder: Mailbox folder to scan (default: INBOX).

    Yields:
        Path strings of saved attachment files.
    """
    host = host or config.EMAIL_IMAP_HOST
    user = user or config.EMAIL_IMAP_USER
    password = password or config.EMAIL_IMAP_PASSWORD

    if not all([host, user, password]):
        logger.warning("Email ingestion skipped — missing IMAP credentials.")
        return

    save_dir = config.EMAIL_INBOX_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    supported_types = {
        "application/pdf",
        "image/jpeg",
        "image/png",
        "image/tiff",
        "image/bmp",
        "image/webp",
    }

    try:
        mail = imaplib.IMAP4_SSL(host)
        mail.login(user, password)
        mail.select(folder)

        # Search for unread emails with "invoice" in subject
        _, ids = mail.search(None, 'UNSEEN SUBJECT "invoice"')

        if not ids[0]:
            logger.info("No new invoice emails found.")
            mail.logout()
            return

        for eid in ids[0].split():
            try:
                _, data = mail.fetch(eid, "(RFC822)")
                msg = email.message_from_bytes(data[0][1])
                subject = msg.get("Subject", "")
                sender = msg.get("From", "")
                logger.info(f"Processing email: '{subject}' from {sender}")

                for part in msg.walk():
                    content_type = part.get_content_type()
                    if content_type not in supported_types:
                        continue

                    filename = part.get_filename()
                    if not filename:
                        continue
                    safe_filename = Path(filename).name
                    if not safe_filename or safe_filename in (".", ".."):
                        logger.warning(f"Skipped unsafe email attachment filename: {filename!r}")
                        continue

                    payload = part.get_payload(decode=True)
                    if not payload:
                        continue

                    save_path = save_dir / safe_filename
                    # Avoid overwriting existing files
                    counter = 1
                    while save_path.exists():
                        stem = Path(safe_filename).stem
                        ext = Path(safe_filename).suffix
                        save_path = save_dir / f"{stem}_{counter}{ext}"
                        counter += 1

                    save_path.write_bytes(payload)
                    logger.info(f"Saved attachment: {save_path}")
                    yield str(save_path)

            except Exception as e:
                logger.error(f"Failed to process email {eid}: {e}")
                continue

        mail.logout()
        logger.info("Email ingestion complete.")

    except imaplib.IMAP4.error as e:
        logger.error(f"IMAP connection failed: {e}")
    except Exception as e:
        logger.error(f"Email ingestion error: {e}")
