"""
SalesGenieAI - Email AI Agent
Generates and sends personalized AI-crafted emails for all CRM scenarios.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.ai.gemini_service import generate_email
from backend.services.email_service import send_email
from backend.database import comm_logs_db, customers_db

logger = logging.getLogger(__name__)

# Supported email types
EMAIL_TYPES = [
    "welcome",
    "thank_you",
    "follow_up",
    "offer",
    "product_recommendation",
    "renewal",
    "payment_reminder",
    "festival_greeting",
    "birthday_wishes",
    "feedback_request",
    "reactivation",
    "vip_appreciation",
    "order_confirmation",
    "upsell",
]


class EmailAgent:
    """
    AI Email Agent.
    Generates personalized emails using Gemini and sends via SMTP/Gmail.
    Logs all communication in Firestore.
    """

    def generate_and_send(
        self,
        email_type: str,
        customer_id: str,
        extra_context: Optional[str] = None,
        send: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate a personalized email for a customer and optionally send it.

        Args:
            email_type: Type of email (see EMAIL_TYPES)
            customer_id: Firestore customer document ID
            extra_context: Additional context for personalization
            send: Whether to actually send the email (False = preview only)

        Returns:
            Dict with email content and send status
        """
        if email_type not in EMAIL_TYPES:
            return {"error": f"Invalid email type. Choose from: {EMAIL_TYPES}"}

        # Fetch customer profile
        customer = customers_db.get(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        # Generate email content via Gemini
        logger.info("Email Agent: generating '%s' email for %s", email_type, customer.get("name"))
        email_content = generate_email(email_type, customer, extra_context)

        result = {
            "email_type": email_type,
            "customer_id": customer_id,
            "customer_name": customer.get("name"),
            "customer_email": customer.get("email"),
            "content": email_content,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sent": False,
        }

        # Send email
        if send and customer.get("email"):
            try:
                send_email(
                    to_email=customer["email"],
                    subject=email_content.get("subject", "Message from SalesGenieAI"),
                    body_html=email_content.get("body_html", ""),
                    body_text=email_content.get("body_text", ""),
                )
                result["sent"] = True
                result["sent_at"] = datetime.now(timezone.utc).isoformat()
                logger.info("Email sent to %s", customer["email"])
            except Exception as exc:
                logger.error("Email send failed: %s", exc)
                result["send_error"] = str(exc)

        # Log communication
        self._log_communication(customer_id, "email", email_type, email_content, result.get("sent", False))
        return result

    def bulk_campaign(
        self,
        email_type: str,
        segment: Optional[str] = None,
        customer_ids: Optional[List[str]] = None,
        extra_context: Optional[str] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Send a bulk email campaign to a customer segment or list.

        Args:
            email_type: Type of email
            segment: Customer segment name (e.g., "VIP", "Inactive")
            customer_ids: Explicit list of customer IDs (overrides segment)
            extra_context: Additional context
            dry_run: If True, generate emails but don't send

        Returns:
            Campaign summary with per-customer results
        """
        # Resolve customer list
        if customer_ids:
            customers = [customers_db.get(cid) for cid in customer_ids if customers_db.get(cid)]
        elif segment:
            customers = customers_db.query("segment", "==", segment)
        else:
            customers = customers_db.list_all(limit=500)

        results = []
        sent_count = 0
        failed_count = 0

        for customer in customers:
            if not customer:
                continue
            result = self.generate_and_send(
                email_type=email_type,
                customer_id=customer["id"],
                extra_context=extra_context,
                send=not dry_run,
            )
            results.append(result)
            if result.get("sent"):
                sent_count += 1
            elif result.get("send_error"):
                failed_count += 1

        return {
            "campaign_type": email_type,
            "segment": segment,
            "total_targeted": len(customers),
            "sent": sent_count,
            "failed": failed_count,
            "skipped": len(customers) - sent_count - failed_count,
            "dry_run": dry_run,
            "results": results,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def preview_email(self, email_type: str, customer_id: str) -> Dict[str, Any]:
        """Generate email preview without sending."""
        return self.generate_and_send(email_type, customer_id, send=False)

    def _log_communication(
        self,
        customer_id: str,
        channel: str,
        comm_type: str,
        content: Dict[str, Any],
        sent: bool,
    ) -> None:
        """Store communication record in Firestore."""
        comm_logs_db.create({
            "customer_id": customer_id,
            "channel": channel,
            "type": comm_type,
            "subject": content.get("subject", ""),
            "preview": content.get("preview_text", "")[:100],
            "sent": sent,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })


# Singleton
email_agent = EmailAgent()
