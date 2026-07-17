"""
SalesGenieAI - Email Service
Sends HTML + plain text emails via SMTP/Gmail.
Supports attachments, templates, and bulk sending.
"""

import logging
import smtplib
import ssl
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config import settings

logger = logging.getLogger(__name__)


def send_email(
    to_email: str,
    subject: str,
    body_html: str = "",
    body_text: str = "",
    cc: Optional[List[str]] = None,
    bcc: Optional[List[str]] = None,
    attachments: Optional[List[str]] = None,
    reply_to: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send a single email via SMTP.

    Args:
        to_email: Recipient email address
        subject: Email subject
        body_html: HTML email body (preferred)
        body_text: Plain text fallback body
        cc: List of CC addresses
        bcc: List of BCC addresses
        attachments: List of file paths to attach
        reply_to: Reply-To address

    Returns:
        {'success': True/False, 'message': str}
    """
    if not settings.smtp_user or not settings.smtp_password:
        logger.warning("Email credentials not configured. Skipping send.")
        return {"success": False, "message": "Email credentials not configured in .env"}

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = f"{settings.email_from_name} <{settings.email_from}>"
        msg["To"] = to_email
        if cc:
            msg["Cc"] = ", ".join(cc)
        if reply_to:
            msg["Reply-To"] = reply_to

        # Attach plain text and HTML parts
        if body_text:
            msg.attach(MIMEText(body_text, "plain", "utf-8"))
        if body_html:
            msg.attach(MIMEText(body_html, "html", "utf-8"))
        elif body_text:
            # Wrap plain text in minimal HTML if no HTML body
            html_fallback = f"<html><body><p>{body_text}</p></body></html>"
            msg.attach(MIMEText(html_fallback, "html", "utf-8"))

        # File attachments
        if attachments:
            for file_path in attachments:
                path = Path(file_path)
                if path.exists():
                    with open(path, "rb") as f:
                        part = MIMEBase("application", "octet-stream")
                        part.set_payload(f.read())
                    encoders.encode_base64(part)
                    part.add_header("Content-Disposition", f'attachment; filename="{path.name}"')
                    msg.attach(part)
                else:
                    logger.warning("Attachment not found: %s", file_path)

        # All recipients
        all_recipients = [to_email] + (cc or []) + (bcc or [])

        # Connect and send
        context = ssl.create_default_context()
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as server:
            server.ehlo()
            server.starttls(context=context)
            server.login(settings.smtp_user, settings.smtp_password)
            server.sendmail(settings.email_from, all_recipients, msg.as_string())

        logger.info("Email sent to %s | Subject: %s", to_email, subject)
        return {"success": True, "message": f"Email sent to {to_email}"}

    except smtplib.SMTPAuthenticationError:
        logger.error("SMTP authentication failed. Check SMTP_USER and SMTP_PASSWORD in .env")
        return {"success": False, "message": "SMTP authentication failed"}
    except smtplib.SMTPException as exc:
        logger.error("SMTP error: %s", exc)
        return {"success": False, "message": str(exc)}
    except Exception as exc:
        logger.error("Email send failed: %s", exc)
        return {"success": False, "message": str(exc)}


def send_bulk_emails(
    recipients: List[Dict[str, Any]],
    subject_template: str,
    body_html_template: str,
    body_text_template: str = "",
) -> Dict[str, Any]:
    """
    Send personalized bulk emails.

    recipients: List of dicts with 'email' and any template variables.
    Templates use Python .format_map() syntax: {name}, {company}, etc.

    Returns:
        Summary with sent/failed counts
    """
    sent = 0
    failed = 0
    errors = []

    for recipient in recipients:
        email = recipient.get("email")
        if not email:
            failed += 1
            continue
        try:
            subject = subject_template.format_map(recipient)
            html = body_html_template.format_map(recipient)
            text = body_text_template.format_map(recipient) if body_text_template else ""

            result = send_email(email, subject, html, text)
            if result.get("success"):
                sent += 1
            else:
                failed += 1
                errors.append({"email": email, "error": result.get("message")})
        except Exception as exc:
            failed += 1
            errors.append({"email": email, "error": str(exc)})

    logger.info("Bulk email: sent=%d, failed=%d", sent, failed)
    return {"sent": sent, "failed": failed, "errors": errors[:10]}


def send_report_email(
    to_email: str,
    report_name: str,
    file_path: str,
    additional_message: str = "",
) -> Dict[str, Any]:
    """Send a report as an email attachment."""
    subject = f"SalesGenieAI Report: {report_name}"
    html = f"""
    <html><body style="font-family: Arial, sans-serif; color: #1e293b;">
    <h2 style="color: #0f172a;">Your {report_name} Report is Ready</h2>
    <p>Please find your requested report attached to this email.</p>
    {f'<p>{additional_message}</p>' if additional_message else ''}
    <hr>
    <p style="color: #64748b; font-size: 12px;">
        Generated by SalesGenieAI &bull; AI-Powered Sales Intelligence
    </p>
    </body></html>
    """
    return send_email(
        to_email=to_email,
        subject=subject,
        body_html=html,
        attachments=[file_path] if file_path else [],
    )


def test_smtp_connection() -> Dict[str, Any]:
    """Verify SMTP credentials and connectivity."""
    try:
        context = ssl.create_default_context()
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as server:
            server.ehlo()
            server.starttls(context=context)
            server.login(settings.smtp_user, settings.smtp_password)
        return {"success": True, "message": "SMTP connection successful"}
    except Exception as exc:
        return {"success": False, "message": str(exc)}
