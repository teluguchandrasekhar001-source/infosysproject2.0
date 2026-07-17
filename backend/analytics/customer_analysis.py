"""
SalesGenieAI - Customer Analytics
Customer behavior analysis, retention metrics,
engagement scoring, and cohort analysis.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.database import customers_db, sales_db, comm_logs_db
from backend.ml.customer_segmentation import get_segment_summary
from backend.ml.clv_prediction import get_clv_summary
from backend.ml.churn_prediction import predict_batch as churn_batch

logger = logging.getLogger(__name__)


def get_customer_overview() -> Dict[str, Any]:
    """
    Top-level customer KPIs for the dashboard.
    """
    all_customers = customers_db.list_all(limit=5000)
    now = datetime.now(timezone.utc)

    new_this_month = [
        c for c in all_customers
        if c.get("created_at", "")[:7] == now.strftime("%Y-%m")
    ]
    returning = [c for c in all_customers if int(c.get("total_orders", 0)) > 1]
    vip = [c for c in all_customers if c.get("segment") == "VIP"]
    inactive = [c for c in all_customers if c.get("segment") == "Inactive"]
    at_risk = [c for c in all_customers if c.get("segment") == "At Risk"]

    total_revenue = sum(float(c.get("total_revenue", 0)) for c in all_customers)
    avg_revenue_per_customer = round(total_revenue / max(len(all_customers), 1), 2)

    return {
        "total_customers": len(all_customers),
        "new_this_month": len(new_this_month),
        "returning_customers": len(returning),
        "vip_customers": len(vip),
        "inactive_customers": len(inactive),
        "at_risk_customers": len(at_risk),
        "total_revenue": round(total_revenue, 2),
        "avg_revenue_per_customer": avg_revenue_per_customer,
        "retention_rate": round(len(returning) / max(len(all_customers), 1) * 100, 1),
    }


def get_customer_growth_trend(months: int = 12) -> List[Dict[str, Any]]:
    """Monthly new customer acquisition trend."""
    all_customers = customers_db.list_all(limit=5000)
    df = pd.DataFrame(all_customers)

    if df.empty or "created_at" not in df.columns:
        return []

    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    df = df.dropna(subset=["created_at"])
    df["month"] = df["created_at"].dt.strftime("%Y-%m")

    monthly = df.groupby("month").size().reset_index(name="new_customers")
    monthly = monthly.tail(months)

    # Add cumulative
    monthly["cumulative"] = monthly["new_customers"].cumsum()
    return monthly.to_dict(orient="records")


def get_retention_analysis() -> Dict[str, Any]:
    """
    Customer retention analysis:
    - Repeat purchase rate
    - Average purchase intervals
    - Churned vs retained counts
    """
    all_customers = customers_db.list_all(limit=5000)
    all_sales = sales_db.list_all(limit=10000)

    df_sales = pd.DataFrame(all_sales)
    if df_sales.empty or "customer_id" not in df_sales.columns:
        return {"error": "No sales data available"}

    # Customers with >1 purchase = retained
    purchase_counts = df_sales.groupby("customer_id").size()
    retained = int((purchase_counts > 1).sum())
    churned = int((purchase_counts == 1).sum())
    retention_rate = round(retained / max(retained + churned, 1) * 100, 1)

    # Average days between purchases
    df_sales["sale_date"] = pd.to_datetime(
        df_sales.get("sale_date", df_sales.get("created_at")),
        errors="coerce", utc=True,
    )
    intervals = []
    for cid, group in df_sales.groupby("customer_id"):
        dates = group["sale_date"].dropna().sort_values()
        if len(dates) > 1:
            diffs = dates.diff().dt.days.dropna()
            intervals.extend(diffs.tolist())

    avg_purchase_interval = round(float(np.mean(intervals)), 1) if intervals else 0

    return {
        "retained_customers": retained,
        "single_purchase_customers": churned,
        "retention_rate": retention_rate,
        "avg_days_between_purchases": avg_purchase_interval,
        "repeat_purchase_rate": retention_rate,
    }


def get_top_customers(limit: int = 10) -> List[Dict[str, Any]]:
    """Top customers sorted by total revenue."""
    customers = customers_db.list_all(limit=1000)
    sorted_customers = sorted(
        customers, key=lambda x: float(x.get("total_revenue", 0)), reverse=True
    )
    return sorted_customers[:limit]


def get_customer_engagement_analysis() -> Dict[str, Any]:
    """
    Engagement metrics by segment:
    - Email open rates
    - Login frequency
    - Communication log counts
    """
    all_customers = customers_db.list_all(limit=5000)
    df = pd.DataFrame(all_customers)

    if df.empty:
        return {}

    result: Dict[str, Any] = {}

    # Email engagement
    if "email_open_rate" in df.columns:
        result["avg_email_open_rate"] = round(float(df["email_open_rate"].mean()), 1)
        result["high_engagement_count"] = int((df["email_open_rate"] >= 50).sum())

    # Login frequency
    if "login_frequency" in df.columns:
        result["avg_login_frequency"] = round(float(df["login_frequency"].mean()), 1)

    # By segment
    if "segment" in df.columns:
        seg_engagement = {}
        for segment in df["segment"].unique():
            seg_df = df[df["segment"] == segment]
            seg_engagement[segment] = {
                "count": len(seg_df),
                "avg_revenue": round(float(seg_df.get("total_revenue", pd.Series([0])).mean()), 2),
                "avg_orders": round(float(seg_df.get("total_orders", pd.Series([0])).mean()), 1),
            }
        result["by_segment"] = seg_engagement

    return result


def get_churn_risk_report(limit: int = 50) -> Dict[str, Any]:
    """
    Identify at-risk customers using churn prediction model.
    Returns sorted list with retention strategies.
    """
    customers = customers_db.list_all(limit=500)

    try:
        predictions = churn_batch(customers)
    except Exception as exc:
        logger.warning("Churn batch prediction failed: %s", exc)
        return {"error": "Churn model not trained yet. Upload data and train first.", "customers": []}

    # Merge predictions with customer data
    results = []
    for customer, pred in zip(customers, predictions):
        if pred.get("churn_probability", 0) >= 30:
            results.append({
                "customer_id": customer.get("id"),
                "name": customer.get("name"),
                "email": customer.get("email"),
                "segment": customer.get("segment"),
                "total_revenue": customer.get("total_revenue", 0),
                **pred,
            })

    results.sort(key=lambda x: x.get("churn_probability", 0), reverse=True)

    return {
        "at_risk_count": len(results),
        "customers": results[:limit],
        "critical_count": len([r for r in results if r.get("risk_level") == "Critical"]),
        "high_count": len([r for r in results if r.get("risk_level") == "High"]),
    }


def get_clv_analysis() -> Dict[str, Any]:
    """Customer Lifetime Value analysis for the full base."""
    customers = customers_db.list_all(limit=2000)
    return get_clv_summary(customers)


def get_cohort_analysis(cohort_period: str = "monthly") -> Dict[str, Any]:
    """
    Simple acquisition cohort analysis.
    Groups customers by signup month and tracks retention.
    """
    all_customers = customers_db.list_all(limit=5000)
    all_sales = sales_db.list_all(limit=10000)

    if not all_customers or not all_sales:
        return {"error": "Insufficient data for cohort analysis"}

    df_c = pd.DataFrame(all_customers)
    df_s = pd.DataFrame(all_sales)

    df_c["created_at"] = pd.to_datetime(df_c.get("created_at", ""), errors="coerce", utc=True)
    df_c["cohort"] = df_c["created_at"].dt.strftime("%Y-%m")

    df_s["sale_date"] = pd.to_datetime(
        df_s.get("sale_date", df_s.get("created_at", "")), errors="coerce", utc=True
    )
    df_s["sale_month"] = df_s["sale_date"].dt.strftime("%Y-%m")

    if "id" not in df_c.columns or "customer_id" not in df_s.columns:
        return {"error": "Missing id/customer_id columns"}

    # Merge customer cohort into sales
    merged = df_s.merge(df_c[["id", "cohort"]], left_on="customer_id", right_on="id", how="left")
    merged = merged.dropna(subset=["cohort"])

    cohort_data = merged.groupby(["cohort", "sale_month"])["customer_id"].nunique().reset_index()
    cohort_data.columns = ["cohort", "sale_month", "active_customers"]

    return {
        "cohorts": cohort_data.to_dict(orient="records"),
        "period": cohort_period,
    }
