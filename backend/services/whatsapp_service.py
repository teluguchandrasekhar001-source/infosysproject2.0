"""
SalesGenieAI - WhatsApp Service
Sends messages via Meta WhatsApp Business Cloud API.
Supports text messages, templates, media, and webhook verification.
"""

import logging
from typing import Any, Dict, List, Optional

import requests

from backend.config import settings

logger = logging.getLogger(__name__)

BASE_URL = settings.whatsapp_api_url
PHONE_ID = settings.whatsapp_phone_number_id
TOKEN = settings.whatsapp_access_token


def _headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json",
    }


def send_whatsapp_message(
    to_number: str,
    message: str,
) -> Dict[str, Any]:
    """
    Send a plain text WhatsApp message.

    Args:
        to_number: Recipient phone number (international format, e.g. '919876543210')
        message: Text message content

    Returns:
        API response dict with 'success' key
    """
    if not PHONE_ID or not TOKEN:
        logger.warning("WhatsApp API credentials not configured.")
        return {"success": False, "message": "WhatsApp credentials not configured in .env"}

    # Normalize phone number (remove +, spaces, dashes)
    phone = to_number.replace("+", "").replace(" ", "").replace("-", "")

    url = f"{BASE_URL}/{PHONE_ID}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": phone,
        "type": "text",
        "text": {"preview_url": False, "body": message},
    }

    try:
        response = requests.post(url, json=payload, headers=_headers(), timeout=15)
        response_data = response.json()

        if response.status_code == 200 and "messages" in response_data:
            msg_id = response_data["messages"][0].get("id")
            logger.info("WhatsApp sent to %s | Message ID: %s", phone, msg_id)
            return {"success": True, "message_id": msg_id, "to": phone}
        else:
            error = response_data.get("error", {}).get("message", "Unknown error")
            logger.error("WhatsApp API error: %s", error)
            return {"success": False, "error": error, "status_code": response.status_code}

    except requests.Timeout:
        return {"success": False, "error": "Request timeout"}
    except Exception as exc:
        logger.error("WhatsApp send failed: %s", exc)
        return {"success": False, "error": str(exc)}


def send_template_message(
    to_number: str,
    template_name: str,
    language_code: str = "en_US",
    components: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Send a pre-approved WhatsApp template message.
    Templates are required for business-initiated conversations after 24h.

    Args:
        to_number: Recipient phone number
        template_name: Approved template name in Meta Business Manager
        language_code: Template language (default: en_US)
        components: Template variable components (header, body, buttons)
    """
    phone = to_number.replace("+", "").replace(" ", "").replace("-", "")
    url = f"{BASE_URL}/{PHONE_ID}/messages"

    payload: Dict[str, Any] = {
        "messaging_product": "whatsapp",
        "to": phone,
        "type": "template",
        "template": {
            "name": template_name,
            "language": {"code": language_code},
        },
    }

    if components:
        payload["template"]["components"] = components

    try:
        response = requests.post(url, json=payload, headers=_headers(), timeout=15)
        data = response.json()
        if response.status_code == 200:
            return {"success": True, "data": data}
        return {"success": False, "error": data.get("error", {}).get("message", "Unknown")}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def send_interactive_message(
    to_number: str,
    body_text: str,
    buttons: List[Dict[str, str]],
    header_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send an interactive button message.

    buttons: [{"id": "btn_1", "title": "Yes"}, {"id": "btn_2", "title": "No"}]
    """
    phone = to_number.replace("+", "").replace(" ", "").replace("-", "")
    url = f"{BASE_URL}/{PHONE_ID}/messages"

    payload: Dict[str, Any] = {
        "messaging_product": "whatsapp",
        "to": phone,
        "type": "interactive",
        "interactive": {
            "type": "button",
            "body": {"text": body_text},
            "action": {
                "buttons": [
                    {"type": "reply", "reply": {"id": b["id"], "title": b["title"][:20]}}
                    for b in buttons[:3]  # Max 3 buttons
                ]
            },
        },
    }

    if header_text:
        payload["interactive"]["header"] = {"type": "text", "text": header_text}

    try:
        response = requests.post(url, json=payload, headers=_headers(), timeout=15)
        data = response.json()
        return {"success": response.status_code == 200, "data": data}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def verify_webhook(
    mode: str,
    token: str,
    challenge: str,
) -> Optional[str]:
    """
    Verify WhatsApp webhook subscription from Meta.
    Returns the challenge string if verification passes, else None.
    """
    if mode == "subscribe" and token == settings.whatsapp_verify_token:
        logger.info("WhatsApp webhook verified successfully.")
        return challenge
    logger.warning("WhatsApp webhook verification failed.")
    return None


def get_message_status(message_id: str) -> Dict[str, Any]:
    """
    Retrieve delivery status for a sent message.
    Note: Status updates come via webhook in production.
    """
    url = f"{BASE_URL}/{message_id}"
    try:
        response = requests.get(url, headers=_headers(), timeout=10)
        return response.json()
    except Exception as exc:
        return {"error": str(exc)}


def send_bulk_messages(
    recipients: List[Dict[str, Any]],
    message_template: str,
) -> Dict[str, Any]:
    """
    Send personalized bulk WhatsApp messages.

    recipients: List of dicts with 'phone' and template variables.
    message_template: Python format string using {name}, {company}, etc.
    """
    sent = 0
    failed = 0
    results = []

    for recipient in recipients:
        phone = recipient.get("phone") or recipient.get("whatsapp_number")
        if not phone:
            failed += 1
            continue
        try:
            message = message_template.format_map(recipient)
            result = send_whatsapp_message(phone, message)
            if result.get("success"):
                sent += 1
            else:
                failed += 1
            results.append({"phone": phone, **result})
        except Exception as exc:
            failed += 1
            results.append({"phone": phone, "success": False, "error": str(exc)})

    return {
        "sent": sent,
        "failed": failed,
        "total": len(recipients),
        "results": results[:20],
    }
