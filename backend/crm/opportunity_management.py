"""
SalesGenieAI - Opportunity Management
Tracks sales opportunities through the pipeline with
weighted revenue forecasting and AI win probability scoring.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.database import opportunities_db, customers_db, leads_db
from backend.ai.gemini_service import generate_business_insight

logger = logging.getLogger(__name__)

STAGES = {
    "prospecting":    {"order": 1, "probability": 10},
    "qualification":  {"order": 2, "probability": 20},
    "needs_analysis": {"order": 3, "probability": 40},
    "proposal":       {"order": 4, "probability": 60},
    "negotiation":    {"order": 5, "probability": 75},
    "closed_won":     {"order": 6, "probability": 100},
    "closed_lost":    {"order": 7, "probability": 0},
}


def create_opportunity(data: Dict[str, Any]) -> Dict[str, Any]:
    """Create a new sales opportunity."""
    stage = data.get("stage", "prospecting")
    if stage not in STAGES:
        stage = "prospecting"

    data["stage"] = stage
    data["win_probability"] = data.get("win_probability", STAGES[stage]["probability"])
    data["weighted_value"] = round(
        float(data.get("value", 0)) * data["win_probability"] / 100, 2
    )
    data["status"] = "open"
    data.setdefault("currency", "USD")

    opp = opportunities_db.create(data)
    logger.info(
        "Opportunity created: %s | Value: %s | Stage: %s",
        opp.get("name"), opp.get("value"), stage,
    )
    return opp


def get_opportunity(opp_id: str) -> Optional[Dict[str, Any]]:
    return opportunities_db.get(opp_id)


def update_opportunity(opp_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Update opportunity and recalculate weighted value."""
    opp = opportunities_db.update(opp_id, data)
    if opp:
        # Recalculate weighted value
        value = float(opp.get("value", 0))
        prob = float(opp.get("win_probability", 0))
        opportunities_db.update(opp_id, {"weighted_value": round(value * prob / 100, 2)})
    return opp or {}


def advance_stage(opp_id: str, new_stage: str, notes: str = "") -> Dict[str, Any]:
    """Move opportunity to the next sales stage."""
    if new_stage not in STAGES:
        return {"error": f"Invalid stage: {new_stage}. Options: {list(STAGES.keys())}"}

    stage_info = STAGES[new_stage]
    opp = opportunities_db.get(opp_id)
    if not opp:
        return {"error": "Opportunity not found"}

    updates: Dict[str, Any] = {
        "stage": new_stage,
        "win_probability": stage_info["probability"],
        "stage_notes": notes,
        "stage_updated_at": datetime.now(timezone.utc).isoformat(),
    }

    if new_stage == "closed_won":
        updates["status"] = "won"
        updates["closed_at"] = datetime.now(timezone.utc).isoformat()
    elif new_stage == "closed_lost":
        updates["status"] = "lost"
        updates["closed_at"] = datetime.now(timezone.utc).isoformat()

    # Recalculate weighted value
    updates["weighted_value"] = round(
        float(opp.get("value", 0)) * stage_info["probability"] / 100, 2
    )

    updated = opportunities_db.update(opp_id, updates)
    logger.info("Opportunity %s advanced to %s", opp_id, new_stage)
    return updated


def list_opportunities(
    limit: int = 100,
    stage: Optional[str] = None,
    customer_id: Optional[str] = None,
    status: str = "open",
) -> List[Dict[str, Any]]:
    """List opportunities with optional filters."""
    filters = []
    if stage:
        filters.append(("stage", "==", stage))
    if customer_id:
        filters.append(("customer_id", "==", customer_id))
    if status:
        filters.append(("status", "==", status))

    return opportunities_db.list_all(limit=limit, filters=filters if filters else None)


def get_pipeline_summary() -> Dict[str, Any]:
    """
    Full pipeline summary with stage-by-stage breakdown,
    weighted revenue, and velocity metrics.
    """
    all_opps = opportunities_db.list_all(limit=2000)
    open_opps = [o for o in all_opps if o.get("status") == "open"]
    won_opps = [o for o in all_opps if o.get("status") == "won"]
    lost_opps = [o for o in all_opps if o.get("status") == "lost"]

    # Stage breakdown
    by_stage: Dict[str, Dict[str, Any]] = {}
    for stage, info in STAGES.items():
        stage_opps = [o for o in open_opps if o.get("stage") == stage]
        by_stage[stage] = {
            "count": len(stage_opps),
            "total_value": round(sum(float(o.get("value", 0)) for o in stage_opps), 2),
            "weighted_value": round(sum(float(o.get("weighted_value", 0)) for o in stage_opps), 2),
            "probability": info["probability"],
        }

    total_pipeline = sum(float(o.get("value", 0)) for o in open_opps)
    weighted_pipeline = sum(float(o.get("weighted_value", 0)) for o in open_opps)
    won_revenue = sum(float(o.get("value", 0)) for o in won_opps)

    win_rate = round(len(won_opps) / max(len(won_opps) + len(lost_opps), 1) * 100, 1)
    avg_deal_size = round(won_revenue / max(len(won_opps), 1), 2)

    # Average days to close
    close_times = []
    for o in won_opps:
        created = o.get("created_at", "")
        closed = o.get("closed_at", "")
        if created and closed:
            try:
                delta = datetime.fromisoformat(closed) - datetime.fromisoformat(created)
                close_times.append(delta.days)
            except Exception:
                pass

    avg_days_to_close = round(sum(close_times) / max(len(close_times), 1), 1)

    return {
        "total_open": len(open_opps),
        "total_won": len(won_opps),
        "total_lost": len(lost_opps),
        "total_pipeline_value": round(total_pipeline, 2),
        "weighted_pipeline_value": round(weighted_pipeline, 2),
        "won_revenue": round(won_revenue, 2),
        "win_rate": win_rate,
        "avg_deal_size": avg_deal_size,
        "avg_days_to_close": avg_days_to_close,
        "by_stage": by_stage,
    }


def get_ai_opportunity_insights() -> Dict[str, Any]:
    """Use Gemini to generate strategic opportunity insights."""
    pipeline = get_pipeline_summary()
    return generate_business_insight(pipeline, insight_type="sales_pipeline")


def delete_opportunity(opp_id: str) -> bool:
    return opportunities_db.delete(opp_id)


def get_forecast_by_close_date(month: Optional[str] = None) -> Dict[str, Any]:
    """
    Revenue forecast by expected close date.
    month format: 'YYYY-MM'
    """
    all_opps = opportunities_db.list_all(limit=2000, filters=[("status", "==", "open")])

    monthly_forecast: Dict[str, Dict[str, float]] = {}
    for opp in all_opps:
        close_date = opp.get("expected_close_date", "")
        if not close_date:
            continue
        try:
            month_key = str(close_date)[:7]
            if month and month_key != month:
                continue
            if month_key not in monthly_forecast:
                monthly_forecast[month_key] = {"total": 0, "weighted": 0, "count": 0}
            monthly_forecast[month_key]["total"] += float(opp.get("value", 0))
            monthly_forecast[month_key]["weighted"] += float(opp.get("weighted_value", 0))
            monthly_forecast[month_key]["count"] += 1
        except Exception:
            pass

    return {
        "monthly_forecast": monthly_forecast,
        "filter_month": month,
    }
