"""
SalesGenieAI - Customer Lifetime Value (CLV) Prediction
Calculates expected future value and revenue contribution of each customer.
Uses historical purchase data + predictive modeling.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.ml.preprocessing import load_from_records, clean_dataframe, engineer_customer_features

logger = logging.getLogger(__name__)


def compute_historical_clv(customer: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute historical CLV using the BG/NBD-inspired formula:
    CLV = Avg Order Value × Purchase Frequency × Customer Lifespan (months)
    """
    total_revenue = float(customer.get("total_revenue", 0))
    total_orders = int(customer.get("total_orders", 0))
    days_since_signup = float(customer.get("days_since_signup", 1))

    months_active = max(days_since_signup / 30, 1)
    avg_order_value = total_revenue / max(total_orders, 1)
    purchase_frequency = total_orders / months_active  # orders per month

    # Historical CLV
    historical_clv = total_revenue

    # Predicted CLV for next 12 months
    monthly_revenue = avg_order_value * purchase_frequency
    predicted_12m_clv = monthly_revenue * 12

    # Churn adjustment (discount by estimated churn prob)
    days_inactive = float(customer.get("days_since_last_purchase", 0))
    churn_factor = max(0.1, 1 - (days_inactive / 365))  # lower if very inactive
    adjusted_clv = predicted_12m_clv * churn_factor

    clv_segment = _clv_to_segment(adjusted_clv)

    return {
        "customer_id": customer.get("id"),
        "customer_name": customer.get("name"),
        "historical_clv": round(historical_clv, 2),
        "predicted_12m_clv": round(predicted_12m_clv, 2),
        "adjusted_clv": round(adjusted_clv, 2),
        "avg_order_value": round(avg_order_value, 2),
        "purchase_frequency_monthly": round(purchase_frequency, 3),
        "months_active": round(months_active, 1),
        "churn_factor": round(churn_factor, 3),
        "clv_segment": clv_segment,
        "clv_color": _clv_segment_color(clv_segment),
        "roi_score": round(adjusted_clv / max(float(customer.get("acquisition_cost", 100)), 1), 2),
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }


def compute_batch_clv(customers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute CLV for all customers and sort by adjusted CLV descending."""
    df = load_from_records(customers)
    df = clean_dataframe(df)
    df = engineer_customer_features(df)

    results = []
    for _, row in df.iterrows():
        clv = compute_historical_clv(row.to_dict())
        results.append(clv)

    return sorted(results, key=lambda x: x["adjusted_clv"], reverse=True)


def get_clv_summary(customers: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a CLV summary report for the full customer base."""
    clv_results = compute_batch_clv(customers)
    if not clv_results:
        return {}

    df = pd.DataFrame(clv_results)
    total_predicted = float(df["predicted_12m_clv"].sum())
    total_historical = float(df["historical_clv"].sum())

    return {
        "total_customers": len(clv_results),
        "total_historical_clv": round(total_historical, 2),
        "total_predicted_12m_clv": round(total_predicted, 2),
        "avg_clv_per_customer": round(float(df["adjusted_clv"].mean()), 2),
        "top_10_clv_customers": clv_results[:10],
        "clv_segments": df["clv_segment"].value_counts().to_dict(),
        "clv_percentiles": {
            "p25": round(float(df["adjusted_clv"].quantile(0.25)), 2),
            "p50": round(float(df["adjusted_clv"].median()), 2),
            "p75": round(float(df["adjusted_clv"].quantile(0.75)), 2),
            "p90": round(float(df["adjusted_clv"].quantile(0.90)), 2),
        },
    }


def _clv_to_segment(clv: float) -> str:
    if clv >= 10000:
        return "Platinum"
    elif clv >= 5000:
        return "Gold"
    elif clv >= 2000:
        return "Silver"
    elif clv >= 500:
        return "Bronze"
    return "Standard"


def _clv_segment_color(segment: str) -> str:
    colors = {
        "Platinum": "#7c3aed",
        "Gold": "#d97706",
        "Silver": "#6b7280",
        "Bronze": "#b45309",
        "Standard": "#3b82f6",
    }
    return colors.get(segment, "#6b7280")
