"""
SalesGenieAI - Sales Agent
Orchestrates ML predictions + Gemini insights to produce
comprehensive sales intelligence reports and recommendations.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.ai.gemini_service import (
    generate_business_insight,
    generate_sales_report,
    answer_sales_question,
)
from backend.database import sales_db, customers_db, leads_db, products_db

logger = logging.getLogger(__name__)


class SalesAgent:
    """
    AI Sales Analyst Agent.
    Combines real data from Firestore with Gemini AI analysis
    to deliver actionable sales intelligence.
    """

    def __init__(self):
        self.name = "SalesGenieAI Sales Agent"

    # ── Data Aggregation ──────────────────────────────────────────────────────

    def _get_sales_summary(self, period: str = "monthly") -> Dict[str, Any]:
        """Aggregate key sales metrics from Firestore."""
        all_sales = sales_db.list_all(limit=1000)
        all_customers = customers_db.list_all(limit=1000)
        all_leads = leads_db.list_all(limit=500)
        all_products = products_db.list_all(limit=200)

        total_revenue = sum(float(s.get("amount", 0)) for s in all_sales)
        closed_deals = [s for s in all_sales if s.get("status") == "closed_won"]
        open_leads = [l for l in all_leads if l.get("status") not in ("converted", "lost")]
        converted_leads = [l for l in all_leads if l.get("status") == "converted"]

        conversion_rate = (
            len(converted_leads) / len(all_leads) * 100 if all_leads else 0
        )

        # Revenue by product
        product_revenue: Dict[str, float] = {}
        for sale in closed_deals:
            pid = sale.get("product_id", "Unknown")
            product_revenue[pid] = product_revenue.get(pid, 0) + float(sale.get("amount", 0))

        top_products = sorted(product_revenue.items(), key=lambda x: x[1], reverse=True)[:5]

        return {
            "period": period,
            "total_revenue": round(total_revenue, 2),
            "total_sales": len(all_sales),
            "closed_deals": len(closed_deals),
            "open_leads": len(open_leads),
            "total_customers": len(all_customers),
            "conversion_rate": round(conversion_rate, 2),
            "avg_deal_size": round(total_revenue / max(len(closed_deals), 1), 2),
            "top_products": [{"product_id": p[0], "revenue": p[1]} for p in top_products],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # ── Core Agent Actions ────────────────────────────────────────────────────

    def analyze_performance(self, period: str = "monthly") -> Dict[str, Any]:
        """
        Full sales performance analysis for a given period.
        Combines KPI computation with Gemini narrative intelligence.
        """
        logger.info("Sales Agent: analyzing %s performance", period)
        summary = self._get_sales_summary(period)
        ai_report = generate_sales_report(summary, period)

        return {
            "kpis": summary,
            "ai_report": ai_report,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_business_insights(self) -> Dict[str, Any]:
        """Generate deep business insights from current data."""
        logger.info("Sales Agent: generating business insights")
        summary = self._get_sales_summary()

        # Enrich with customer segment counts
        customers = customers_db.list_all(limit=1000)
        segment_counts: Dict[str, int] = {}
        for c in customers:
            seg = c.get("segment", "Unknown")
            segment_counts[seg] = segment_counts.get(seg, 0) + 1

        analysis_data = {
            **summary,
            "customer_segments": segment_counts,
        }
        return generate_business_insight(analysis_data, insight_type="sales_performance")

    def chat(self, question: str, extra_context: Optional[str] = None) -> str:
        """
        Answer a natural language question about the business.
        This is the core of the AI Chat Assistant.
        """
        logger.info("Sales Agent: answering question: %s", question[:80])
        data_context = self._get_sales_summary()

        # Add lead stats
        all_leads = leads_db.list_all(limit=500)
        lead_scores = [l.get("score", 0) for l in all_leads if l.get("score")]
        data_context["avg_lead_score"] = (
            round(sum(lead_scores) / len(lead_scores), 1) if lead_scores else 0
        )

        if extra_context:
            data_context["extra_context"] = extra_context

        return answer_sales_question(question, data_context)

    def get_top_customers(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Return top customers by total revenue."""
        customers = customers_db.list_all(limit=500)
        return sorted(customers, key=lambda x: float(x.get("total_revenue", 0)), reverse=True)[:limit]

    def get_pipeline_summary(self) -> Dict[str, Any]:
        """Summarize the sales pipeline by stage."""
        opportunities = leads_db.list_all(limit=500)
        pipeline: Dict[str, Dict[str, Any]] = {}

        for opp in opportunities:
            stage = opp.get("stage", "Unknown")
            if stage not in pipeline:
                pipeline[stage] = {"count": 0, "value": 0.0}
            pipeline[stage]["count"] += 1
            pipeline[stage]["value"] += float(opp.get("estimated_value", 0))

        return {
            "stages": pipeline,
            "total_pipeline_value": sum(v["value"] for v in pipeline.values()),
            "total_opportunities": sum(v["count"] for v in pipeline.values()),
        }

    def get_revenue_trend(self, months: int = 12) -> List[Dict[str, Any]]:
        """Compute monthly revenue trend for chart visualization."""
        all_sales = sales_db.list_all(limit=5000)
        monthly: Dict[str, float] = {}

        for sale in all_sales:
            if sale.get("status") != "closed_won":
                continue
            try:
                date_str = sale.get("sale_date") or sale.get("created_at", "")
                if date_str:
                    dt = datetime.fromisoformat(str(date_str)[:10])
                    key = dt.strftime("%Y-%m")
                    monthly[key] = monthly.get(key, 0) + float(sale.get("amount", 0))
            except (ValueError, TypeError):
                continue

        # Sort and return last N months
        sorted_months = sorted(monthly.items())[-months:]
        return [{"month": m, "revenue": round(r, 2)} for m, r in sorted_months]


# Singleton instance
sales_agent = SalesAgent()
