"""
SalesGenieAI - WhatsApp AI Agent
Generates and sends personalized WhatsApp messages via Meta Business Cloud API.
Tracks delivery, read receipts, and replies.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.ai.gemini_service import generate_whatsapp_message
from backend.services.whatsapp_service import send_whatsapp_message, send_template_message
from backend.database import comm_logs_db, customers_db

logger = logging.getLogger(__name__)

WHATSAPP_MESSAGE_TYPES = [
    "welcome",
    "customer_appreciation",
    "offer",
    "product_suggestion",
    "order_update",
    "payment_reminder",
    "meeting_reminder",
    "festival_wishes",
    "birthday_wishes",
    "feedback_request",
    "follow_up",
    "vip_notification",
    "reactivation",
]


class WhatsAppAgent:
    """
    AI WhatsApp Agent.
    Generates personalized messages with Gemini and dispatches via Meta API.
    """

    def send_personalized_message(
        self,
        message_type: str,
        customer_id: str,
        extra_context: Optional[str] = None,
        use_ai: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate and send a personalized WhatsApp message.

        Args:
            message_type: Type from WHATSAPP_MESSAGE_TYPES
            customer_id: Firestore customer ID
            extra_context: Extra personalization context
            use_ai: Use Gemini to generate message (False uses template fallback)
        """
        if message_type not in WHATSAPP_MESSAGE_TYPES:
            return {"error": f"Invalid type. Choose from: {WHATSAPP_MESSAGE_TYPES}"}

        customer = customers_db.get(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        phone = customer.get("phone") or customer.get("whatsapp_number")
        if not phone:
            return {"error": "Customer has no phone/WhatsApp number on file"}

        # Generate message via Gemini
        if use_ai:
            logger.info("WhatsApp Agent: generating '%s' message for %s", message_type, customer.get("name"))
            msg_content = generate_whatsapp_message(message_type, customer, extra_context)
            message_text = msg_content.get("emoji_enhanced") or msg_content.get("message", "")
        else:
            message_text = self._get_fallback_message(message_type, customer)

        # Send via Meta API
        send_result = send_whatsapp_message(phone, message_text)

        result = {
            "message_type": message_type,
            "customer_id": customer_id,
            "customer_name": customer.get("name"),
            "phone": phone,
            "message": message_text,
            "send_result": send_result,
            "sent": send_result.get("success", False),
            "sent_at": datetime.now(timezone.utc).isoformat(),
        }

        # Log communication
        self._log_communication(customer_id, message_type, message_text, result["sent"])
        return result

    def send_bulk_campaign(
        self,
        message_type: str,
        segment: Optional[str] = None,
        customer_ids: Optional[List[str]] = None,
        extra_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send WhatsApp campaign to a segment or list of customers."""
        if customer_ids:
            customers = [customers_db.get(cid) for cid in customer_ids if customers_db.get(cid)]
        elif segment:
            customers = customers_db.query("segment", "==", segment)
        else:
            return {"error": "Provide segment or customer_ids for bulk send"}

        results = []
        sent_count = 0
        failed_count = 0

        for customer in customers:
            if not customer:
                continue
            result = self.send_personalized_message(
                message_type=message_type,
                customer_id=customer["id"],
                extra_context=extra_context,
            )
            results.append(result)
            if result.get("sent"):
                sent_count += 1
            else:
                failed_count += 1

        return {
            "campaign_type": message_type,
            "segment": segment,
            "total": len(customers),
            "sent": sent_count,
            "failed": failed_count,
            "results": results,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }

    def handle_incoming_message(self, webhook_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process incoming WhatsApp webhook messages.
        Logs interaction and can trigger automated AI responses.
        """
        try:
            entry = webhook_data.get("entry", [{}])[0]
            changes = entry.get("changes", [{}])[0]
            value = changes.get("value", {})
            messages = value.get("messages", [])

            if not messages:
                return {"status": "no_messages"}

            msg = messages[0]
            from_number = msg.get("from")
            msg_text = msg.get("text", {}).get("body", "")
            msg_id = msg.get("id")
            timestamp = msg.get("timestamp")

            # Log incoming message
            comm_logs_db.create({
                "channel": "whatsapp",
                "direction": "incoming",
                "from_number": from_number,
                "message": msg_text,
                "message_id": msg_id,
                "timestamp": timestamp,
            })

            logger.info("WhatsApp incoming from %s: %s", from_number, msg_text[:50])
            return {"status": "processed", "from": from_number, "message": msg_text}

        except Exception as exc:
            logger.error("WhatsApp webhook error: %s", exc)
            return {"status": "error", "detail": str(exc)}

    def _get_fallback_message(self, message_type: str, customer: Dict[str, Any]) -> str:
        """Simple template fallback when AI generation is disabled."""
        name = customer.get("name", "Valued Customer").split()[0]
        templates = {
            "welcome": f"Hi {name}! 👋 Welcome! We're excited to have you with us.",
            "birthday_wishes": f"🎂 Happy Birthday {name}! Wishing you a wonderful day!",
            "payment_reminder": f"Hi {name}, this is a friendly reminder about your pending payment. Please reach out if you need help.",
            "follow_up": f"Hi {name} 👋 Just checking in — is there anything we can help you with today?",
            "offer": f"Hi {name}! 🎉 We have a special offer just for you. Reply to learn more!",
        }
        return templates.get(message_type, f"Hi {name}! Thank you for being our valued customer. 🙏")

    def _log_communication(
        self, customer_id: str, msg_type: str, message: str, sent: bool
    ) -> None:
        """Log WhatsApp communication to Firestore."""
        comm_logs_db.create({
            "customer_id": customer_id,
            "channel": "whatsapp",
            "type": msg_type,
            "message": message[:500],
            "sent": sent,
            "direction": "outgoing",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })


# Singleton
whatsapp_agent = WhatsAppAgent()
