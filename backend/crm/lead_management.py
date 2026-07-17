"""
SalesGenieAI - Lead Management
Full lead lifecycle: capture → score → nurture → convert.
Integrates ML lead scoring + Gemini AI insights.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.database import leads_db, customers_db
from backend.ml.lead_scoring import predict as score_lead
from backend.ai.gemini_service import generate_lead_insight

logger = logging.getLogger(__name__)

LEAD_STAGES = [
    "new", "contacted", "qualified", "proposal", "negotiation", "converted", "lost"
]

LEAD_SOURCES = [
    "website", "referral", "social_media", "cold_email",
    "event", "paid_ad", "partner", "inbound_call", "other"
]


def create_lead(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a new lead with automatic ML scoring and AI insight.
    """
    data.setdefault("stage", "new")
    data.setdefault("status", "open")
    data.setdefault("followup_count", 0)
    data.setdefault("days_in_pipeline", 0)

    # Auto-score with ML
    ml_score = score_lead(data)
    data["score"] = ml_score.get("score", 50)
    data["score_category"] = ml_score.get("category", "Warm")
    data["score_color"] = ml_score.get("color", "#eab308")
    data["conversion_probability"] = ml_score.get("probability", 0.5)

    # AI lead insight
    try:
        ai_insight = generate_lead_insight(data)
        data["ai_insight"] = ai_insight
        data["next_best_action"] = ai_insight.get("next_best_action", "")
    except Exception as exc:
        logger.warning("Lead AI insight failed: %s", exc)

    lead = leads_db.create(data)
    logger.info("Lead created: %s | Score: %s (%s)", lead.get("name"), data["score"], data["score_category"])
    return lead


def get_lead(lead_id: str) -> Optional[Dict[str, Any]]:
    return leads_db.get(lead_id)


def update_lead(lead_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Update lead and re-score if key fields changed."""
    updated = leads_db.update(lead_id, data)

    # Re-score if stage or engagement changed
    rescore_triggers = {"engagement_score", "email_opens", "website_visits", "demo_requested"}
    if rescore_triggers.intersection(data.keys()):
        ml_score = score_lead(updated)
        leads_db.update(lead_id, {
            "score": ml_score.get("score", 50),
            "score_category": ml_score.get("category", "Warm"),
            "conversion_probability": ml_score.get("probability", 0.5),
        })
        updated.update({"score": ml_score.get("score", 50)})

    return updated


def delete_lead(lead_id: str) -> bool:
    return leads_db.delete(lead_id)


def list_leads(
    limit: int = 100,
    stage: Optional[str] = None,
    category: Optional[str] = None,
    assigned_to: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List leads with optional filters."""
    filters = []
    if stage:
        filters.append(("stage", "==", stage))
    if category:
        filters.append(("score_category", "==", category))
    if assigned_to:
        filters.append(("assigned_to", "==", assigned_to))

    return leads_db.list_all(limit=limit, filters=filters if filters else None)


def advance_stage(lead_id: str, new_stage: str, notes: str = "") -> Dict[str, Any]:
    """
    Move a lead to the next pipeline stage.
    Automatically converts to customer if stage = 'converted'.
    """
    if new_stage not in LEAD_STAGES:
        return {"error": f"Invalid stage. Choose from: {LEAD_STAGES}"}

    lead = leads_db.get(lead_id)
    if not lead:
        return {"error": "Lead not found"}

    update_data = {
        "stage": new_stage,
        "status": "converted" if new_stage == "converted" else ("lost" if new_stage == "lost" else "open"),
        "stage_updated_at": datetime.now(timezone.utc).isoformat(),
        "stage_notes": notes,
    }

    # Auto-calculate days in pipeline
    created = lead.get("created_at", "")
    if created:
        try:
            delta = datetime.now(timezone.utc) - datetime.fromisoformat(created)
            update_data["days_in_pipeline"] = delta.days
        except Exception:
            pass

    updated = leads_db.update(lead_id, update_data)

    # Convert lead to customer
    if new_stage == "converted":
        _convert_to_customer(lead)

    logger.info("Lead %s advanced to stage: %s", lead_id, new_stage)
    return updated


def _convert_to_customer(lead: Dict[str, Any]) -> Dict[str, Any]:
    """Create a customer record from a converted lead."""
    customer_data = {
        "name": lead.get("name", ""),
        "email": lead.get("email", ""),
        "phone": lead.get("phone", ""),
        "company": lead.get("company", ""),
        "industry": lead.get("industry", ""),
        "source": lead.get("source", ""),
        "lead_id": lead.get("id"),
        "segment": "New",
        "total_orders": 0,
        "total_revenue": 0.0,
        "notes": f"Converted from lead on {datetime.now(timezone.utc).date()}",
    }

    # Check if customer with this email already exists
    existing = customers_db.query("email", "==", lead.get("email", ""))
    if not existing:
        customer = customers_db.create(customer_data)
        logger.info("Lead converted to customer: %s", customer.get("name"))
        return customer

    return existing[0] if existing else {}


def log_activity(lead_id: str, activity_type: str, notes: str = "") -> Dict[str, Any]:
    """
    Log a sales activity on a lead (call, email, meeting, demo).
    Increments followup_count automatically.
    """
    lead = leads_db.get(lead_id)
    if not lead:
        return {"error": "Lead not found"}

    followup_count = int(lead.get("followup_count", 0)) + 1
    updated = leads_db.update(lead_id, {
        "followup_count": followup_count,
        "last_activity_type": activity_type,
        "last_activity_notes": notes,
        "last_activity_at": datetime.now(timezone.utc).isoformat(),
    })
    return updated


def get_pipeline_kanban() -> Dict[str, List[Dict[str, Any]]]:
    """
    Return leads grouped by stage for Kanban board view.
    """
    all_leads = leads_db.list_all(limit=500)
    kanban: Dict[str, List] = {stage: [] for stage in LEAD_STAGES}

    for lead in all_leads:
        stage = lead.get("stage", "new")
        if stage in kanban:
            kanban[stage].append(lead)

    return kanban


def get_lead_stats() -> Dict[str, Any]:
    """Summary statistics for the leads dashboard."""
    all_leads = leads_db.list_all(limit=2000)

    total = len(all_leads)
    converted = len([l for l in all_leads if l.get("stage") == "converted"])
    lost = len([l for l in all_leads if l.get("stage") == "lost"])
    open_leads = total - converted - lost

    scores = [float(l.get("score", 0)) for l in all_leads if l.get("score")]
    avg_score = round(sum(scores) / max(len(scores), 1), 1)

    hot_leads = len([l for l in all_leads if l.get("score_category") in ("Hot", "Very Hot")])

    conversion_rate = round(converted / max(total, 1) * 100, 1)
    pipeline_value = sum(float(l.get("estimated_value", 0)) for l in all_leads if l.get("stage") not in ("converted", "lost"))

    return {
        "total": total,
        "open": open_leads,
        "converted": converted,
        "lost": lost,
        "hot_leads": hot_leads,
        "avg_score": avg_score,
        "conversion_rate": conversion_rate,
        "pipeline_value": round(pipeline_value, 2),
        "by_stage": {s: len([l for l in all_leads if l.get("stage") == s]) for s in LEAD_STAGES},
        "by_category": {
            cat: len([l for l in all_leads if l.get("score_category") == cat])
            for cat in ["Cold", "Warm", "Hot", "Very Hot"]
        },
    }


def bulk_score_leads() -> Dict[str, Any]:
    """Re-score all open leads. Run as scheduled job."""
    open_leads = leads_db.list_all(limit=1000, filters=[("status", "==", "open")])
    updated = 0

    for lead in open_leads:
        ml_score = score_lead(lead)
        leads_db.update(lead["id"], {
            "score": ml_score.get("score", 50),
            "score_category": ml_score.get("category", "Warm"),
            "conversion_probability": ml_score.get("probability", 0.5),
        })
        updated += 1

    return {"updated": updated, "timestamp": datetime.now(timezone.utc).isoformat()}
