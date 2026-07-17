"""
SalesGenieAI - Customer Management (CRM)
Full Customer 360 profile management with health scoring,
segmentation, CLV, and AI-powered insights.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.database import customers_db, sales_db, comm_logs_db
from backend.ml.customer_segmentation import segment_customers, get_segment_summary
from backend.ml.churn_prediction import predict as predict_churn
from backend.ml.clv_prediction import compute_historical_clv
from backend.ml.recommendation import recommendation_engine
from backend.ai.gemini_service import analyze_customer

logger = logging.getLogger(__name__)


# ── Customer Health Score ─────────────────────────────────────────────────────

def compute_health_score(customer: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calculate a 0-100 customer health score based on:
    - Recency (last purchase)
    - Frequency (order count)
    - Monetary (revenue)
    - Engagement (email opens, logins)
    - Support (tickets)
    """
    score = 0.0
    breakdown = {}

    # Recency (30 pts) — lower days = better
    days_inactive = float(customer.get("days_since_last_purchase", 365))
    recency_score = max(0, 30 - (days_inactive / 12))
    score += recency_score
    breakdown["recency"] = round(recency_score, 1)

    # Frequency (25 pts)
    orders = min(int(customer.get("total_orders", 0)), 50)
    freq_score = (orders / 50) * 25
    score += freq_score
    breakdown["frequency"] = round(freq_score, 1)

    # Monetary (25 pts)
    revenue = min(float(customer.get("total_revenue", 0)), 50000)
    monetary_score = (revenue / 50000) * 25
    score += monetary_score
    breakdown["monetary"] = round(monetary_score, 1)

    # Engagement (10 pts)
    email_open_rate = float(customer.get("email_open_rate", 0))
    eng_score = min(email_open_rate / 100 * 10, 10)
    score += eng_score
    breakdown["engagement"] = round(eng_score, 1)

    # Support penalty (10 pts deducted for tickets)
    tickets = int(customer.get("support_tickets", 0))
    support_score = max(0, 10 - tickets * 2)
    score += support_score
    breakdown["support"] = round(support_score, 1)

    final_score = round(min(score, 100), 1)
    label = _health_label(final_score)

    return {
        "health_score": final_score,
        "health_label": label,
        "health_color": _health_color(label),
        "breakdown": breakdown,
    }


def _health_label(score: float) -> str:
    if score >= 80: return "Excellent"
    if score >= 60: return "Good"
    if score >= 40: return "Fair"
    if score >= 20: return "At Risk"
    return "Critical"


def _health_color(label: str) -> str:
    return {
        "Excellent": "#16a34a", "Good": "#22c55e",
        "Fair": "#eab308", "At Risk": "#f97316", "Critical": "#ef4444"
    }.get(label, "#6b7280")


# ── CRUD Operations ───────────────────────────────────────────────────────────

def create_customer(data: Dict[str, Any]) -> Dict[str, Any]:
    """Create a new customer with enriched computed fields."""
    data.setdefault("total_orders", 0)
    data.setdefault("total_revenue", 0.0)
    data.setdefault("segment", "New")
    data.setdefault("status", "active")
    data.setdefault("email_open_rate", 0.0)
    data.setdefault("support_tickets", 0)
    data.setdefault("login_frequency", 0)

    # Compute initial scores
    health = compute_health_score(data)
    data.update(health)

    customer = customers_db.create(data)
    logger.info("Customer created: %s", customer.get("name"))
    return customer


def get_customer(customer_id: str, full_profile: bool = False) -> Optional[Dict[str, Any]]:
    """
    Fetch a customer by ID.
    full_profile=True adds purchase history, communications, and AI analysis.
    """
    customer = customers_db.get(customer_id)
    if not customer:
        return None

    if full_profile:
        # Attach purchase history
        customer["purchase_history"] = sales_db.query("customer_id", "==", customer_id)

        # Attach communication history
        customer["communication_history"] = comm_logs_db.query("customer_id", "==", customer_id)

        # Recompute health score
        customer.update(compute_health_score(customer))

        # CLV
        customer["clv"] = compute_historical_clv(customer)

    return customer


def update_customer(customer_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Update customer and recompute health score."""
    updated = customers_db.update(customer_id, data)
    if updated:
        health = compute_health_score(updated)
        customers_db.update(customer_id, health)
        updated.update(health)
    return updated


def delete_customer(customer_id: str) -> bool:
    return customers_db.delete(customer_id)


def list_customers(
    limit: int = 100,
    segment: Optional[str] = None,
    search: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List customers with optional segment filter or name/email search."""
    filters = []
    if segment:
        filters.append(("segment", "==", segment))

    customers = customers_db.list_all(limit=limit, filters=filters if filters else None)

    # Client-side search (Firestore doesn't support LIKE queries)
    if search:
        search_lower = search.lower()
        customers = [
            c for c in customers
            if search_lower in c.get("name", "").lower()
            or search_lower in c.get("email", "").lower()
            or search_lower in c.get("company", "").lower()
        ]

    return customers


def get_customer_360(customer_id: str) -> Dict[str, Any]:
    """
    Complete Customer 360 view:
    - Profile + history
    - Health score
    - CLV
    - Churn prediction
    - Segment
    - Recommendations
    - AI analysis
    """
    customer = get_customer(customer_id, full_profile=True)
    if not customer:
        return {"error": "Customer not found"}

    # ML predictions
    churn = predict_churn(customer)
    clv = compute_historical_clv(customer)

    # Product recommendations
    try:
        recommendation_engine.load()
        recs = recommendation_engine.get_recommendations(customer_id, top_n=5)
    except Exception:
        recs = {}

    # AI analysis
    ai_analysis = analyze_customer(customer)

    return {
        "profile": customer,
        "health": compute_health_score(customer),
        "churn_prediction": churn,
        "clv": clv,
        "recommendations": recs,
        "ai_analysis": ai_analysis,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def bulk_update_segments() -> Dict[str, Any]:
    """Re-segment all customers using ML. Run periodically."""
    customers = customers_db.list_all(limit=5000)
    segmented = segment_customers(customers)

    updated = 0
    for c in segmented:
        customers_db.update(c["id"], {
            "segment": c.get("segment"),
            "rfm_score": c.get("rfm_score"),
            "segment_color": c.get("segment_color"),
        })
        updated += 1

    return {"updated": updated, "timestamp": datetime.now(timezone.utc).isoformat()}


def get_customer_stats() -> Dict[str, Any]:
    """Dashboard stats: totals, segments, new this month."""
    all_customers = customers_db.list_all(limit=5000)
    now = datetime.now(timezone.utc)

    new_this_month = [
        c for c in all_customers
        if c.get("created_at", "")[:7] == now.strftime("%Y-%m")
    ]
    vip = [c for c in all_customers if c.get("segment") == "VIP"]
    at_risk = [c for c in all_customers if c.get("segment") in ("At Risk", "Inactive")]

    segment_summary = get_segment_summary(all_customers)

    return {
        "total": len(all_customers),
        "new_this_month": len(new_this_month),
        "vip_count": len(vip),
        "at_risk_count": len(at_risk),
        "segment_distribution": segment_summary.get("segments", {}),
        "returning_customers": len([c for c in all_customers if int(c.get("total_orders", 0)) > 1]),
    }
