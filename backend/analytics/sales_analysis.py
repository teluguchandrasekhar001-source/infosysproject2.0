"""
SalesGenieAI - Sales Analytics
Deep sales performance analysis: revenue trends, growth rates,
product performance, team performance, target achievement.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.database import sales_db, customers_db, leads_db, products_db
from backend.ai.gemini_service import generate_sales_report, generate_business_insight

logger = logging.getLogger(__name__)


# ── Core Analytics ────────────────────────────────────────────────────────────

def get_revenue_overview() -> Dict[str, Any]:
    """
    Complete revenue overview:
    - Total, MTD, QTD, YTD
    - Growth vs prior period
    - Daily/weekly/monthly trend
    """
    all_sales = sales_db.list_all(limit=10000)
    closed = [s for s in all_sales if s.get("status") == "closed_won"]

    if not closed:
        return {"total_revenue": 0, "message": "No closed sales data found."}

    df = pd.DataFrame(closed)
    df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0)
    df["sale_date"] = pd.to_datetime(df.get("sale_date", df.get("created_at")), errors="coerce", utc=True)
    df = df.dropna(subset=["sale_date"])

    now = datetime.now(timezone.utc)

    def period_revenue(start: datetime, end: datetime) -> float:
        mask = (df["sale_date"] >= pd.Timestamp(start)) & (df["sale_date"] < pd.Timestamp(end))
        return round(float(df[mask]["amount"].sum()), 2)

    # Period boundaries
    mtd_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    qtd_start = now.replace(month=((now.month - 1) // 3) * 3 + 1, day=1, hour=0, minute=0, second=0, microsecond=0)
    ytd_start = now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    last_30 = now - timedelta(days=30)
    last_90 = now - timedelta(days=90)
    last_365 = now - timedelta(days=365)
    prior_30_start = now - timedelta(days=60)
    prior_30_end = last_30

    mtd_rev = period_revenue(mtd_start, now)
    qtd_rev = period_revenue(qtd_start, now)
    ytd_rev = period_revenue(ytd_start, now)
    last30_rev = period_revenue(last_30, now)
    prior30_rev = period_revenue(prior_30_start, prior_30_end)
    total_rev = float(df["amount"].sum())

    growth_rate = round((last30_rev - prior30_rev) / max(prior30_rev, 1) * 100, 1)

    # Monthly trend (last 12 months)
    df["month_key"] = df["sale_date"].dt.strftime("%Y-%m")
    monthly = df.groupby("month_key")["amount"].sum().reset_index()
    monthly.columns = ["month", "revenue"]
    monthly["revenue"] = monthly["revenue"].round(2)
    monthly_trend = monthly.tail(12).to_dict(orient="records")

    # Daily trend (last 30 days)
    df["day_key"] = df["sale_date"].dt.strftime("%Y-%m-%d")
    last30_df = df[df["sale_date"] >= pd.Timestamp(last_30)]
    daily = last30_df.groupby("day_key")["amount"].sum().reset_index()
    daily.columns = ["date", "revenue"]
    daily_trend = daily.to_dict(orient="records")

    # Weekly trend
    df["week_key"] = df["sale_date"].dt.strftime("%Y-W%U")
    weekly = df[df["sale_date"] >= pd.Timestamp(last_90)].groupby("week_key")["amount"].sum().reset_index()
    weekly.columns = ["week", "revenue"]
    weekly_trend = weekly.to_dict(orient="records")

    return {
        "total_revenue": round(total_rev, 2),
        "mtd_revenue": mtd_rev,
        "qtd_revenue": qtd_rev,
        "ytd_revenue": ytd_rev,
        "last_30_days": last30_rev,
        "last_90_days": period_revenue(last_90, now),
        "last_365_days": period_revenue(last_365, now),
        "growth_rate_30d": growth_rate,
        "avg_daily_revenue": round(last30_rev / 30, 2),
        "total_transactions": len(closed),
        "avg_transaction_value": round(total_rev / max(len(closed), 1), 2),
        "monthly_trend": monthly_trend,
        "daily_trend": daily_trend,
        "weekly_trend": weekly_trend,
    }


def get_product_performance() -> Dict[str, Any]:
    """
    Product-level performance:
    - Top 10 products by revenue
    - Bottom 5 by performance
    - Product revenue share
    - Units sold
    """
    sales = sales_db.list_all(limit=10000)
    closed = [s for s in sales if s.get("status") == "closed_won"]
    products = {p["id"]: p for p in products_db.list_all(limit=500)}

    if not closed:
        return {"top_products": [], "message": "No sales data"}

    df = pd.DataFrame(closed)
    df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0)

    if "product_id" not in df.columns:
        return {"top_products": [], "message": "No product_id in sales data"}

    product_agg = df.groupby("product_id").agg(
        revenue=("amount", "sum"),
        units=("amount", "count"),
        avg_price=("amount", "mean"),
    ).reset_index().sort_values("revenue", ascending=False)

    total_rev = float(product_agg["revenue"].sum())

    product_list = []
    for _, row in product_agg.iterrows():
        pid = row["product_id"]
        prod_info = products.get(pid, {})
        product_list.append({
            "product_id": pid,
            "name": prod_info.get("name", pid),
            "category": prod_info.get("category", "Unknown"),
            "revenue": round(float(row["revenue"]), 2),
            "units_sold": int(row["units"]),
            "avg_price": round(float(row["avg_price"]), 2),
            "revenue_share": round(float(row["revenue"]) / max(total_rev, 1) * 100, 1),
        })

    return {
        "top_products": product_list[:10],
        "bottom_products": product_list[-5:] if len(product_list) >= 5 else product_list,
        "total_products_sold": len(product_list),
        "total_revenue": round(total_rev, 2),
    }


def get_conversion_metrics() -> Dict[str, Any]:
    """Lead conversion funnel analysis."""
    all_leads = leads_db.list_all(limit=5000)

    stages = {
        "total_leads": len(all_leads),
        "contacted": len([l for l in all_leads if l.get("stage") not in ("new",)]),
        "qualified": len([l for l in all_leads if l.get("stage") in ("qualified", "proposal", "negotiation", "converted")]),
        "proposal_sent": len([l for l in all_leads if l.get("stage") in ("proposal", "negotiation", "converted")]),
        "converted": len([l for l in all_leads if l.get("stage") == "converted"]),
        "lost": len([l for l in all_leads if l.get("stage") == "lost"]),
    }

    total = max(stages["total_leads"], 1)
    return {
        "funnel": stages,
        "contact_rate": round(stages["contacted"] / total * 100, 1),
        "qualification_rate": round(stages["qualified"] / total * 100, 1),
        "proposal_rate": round(stages["proposal_sent"] / total * 100, 1),
        "conversion_rate": round(stages["converted"] / total * 100, 1),
        "win_rate": round(stages["converted"] / max(stages["converted"] + stages["lost"], 1) * 100, 1),
        "loss_rate": round(stages["lost"] / total * 100, 1),
    }


def get_sales_by_period(period: str = "monthly") -> Dict[str, Any]:
    """Break down revenue by daily / weekly / monthly / quarterly / yearly."""
    sales = sales_db.list_all(limit=10000)
    closed = [s for s in sales if s.get("status") == "closed_won"]

    if not closed:
        return {"data": [], "period": period}

    df = pd.DataFrame(closed)
    df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0)
    df["sale_date"] = pd.to_datetime(df.get("sale_date", df.get("created_at")), errors="coerce", utc=True)
    df = df.dropna(subset=["sale_date"])

    format_map = {
        "daily": ("%Y-%m-%d", "D"),
        "weekly": ("%Y-W%U", "W"),
        "monthly": ("%Y-%m", "M"),
        "quarterly": ("Q%q-%Y", "Q"),
        "yearly": ("%Y", "Y"),
    }

    fmt, _ = format_map.get(period, ("%Y-%m", "M"))
    df["period_key"] = df["sale_date"].dt.strftime(fmt)

    grouped = df.groupby("period_key").agg(
        revenue=("amount", "sum"),
        count=("amount", "count"),
        avg=("amount", "mean"),
    ).reset_index().sort_values("period_key")

    data = grouped.rename(columns={"period_key": "period"}).to_dict(orient="records")
    for d in data:
        d["revenue"] = round(float(d["revenue"]), 2)
        d["avg"] = round(float(d["avg"]), 2)

    return {"data": data, "period": period}


def get_target_achievement(targets: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Compare actual revenue against sales targets."""
    revenue = get_revenue_overview()

    default_targets = targets or {
        "monthly": revenue.get("avg_daily_revenue", 0) * 30 * 1.2,  # 20% above avg
        "quarterly": revenue.get("qtd_revenue", 0) * 1.15,
        "yearly": revenue.get("ytd_revenue", 0) * 1.10,
    }

    achievements = {}
    for period, target in default_targets.items():
        actual_key = {"monthly": "mtd_revenue", "quarterly": "qtd_revenue", "yearly": "ytd_revenue"}.get(period)
        actual = revenue.get(actual_key, 0)
        pct = round(actual / max(target, 1) * 100, 1)
        achievements[period] = {
            "target": round(target, 2),
            "actual": actual,
            "achievement_pct": pct,
            "gap": round(max(target - actual, 0), 2),
            "status": "achieved" if pct >= 100 else ("on_track" if pct >= 80 else "behind"),
        }

    return {"achievements": achievements}


def get_ai_sales_report(period: str = "monthly") -> Dict[str, Any]:
    """Generate full AI-powered sales report via Gemini."""
    revenue_data = get_revenue_overview()
    product_data = get_product_performance()
    conversion_data = get_conversion_metrics()

    combined = {
        **revenue_data,
        "products": product_data,
        "conversion": conversion_data,
    }
    return generate_sales_report(combined, period)
