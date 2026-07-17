"""
SalesGenieAI - Google Gemini AI Service
Central interface for all AI-generated content: insights, emails,
reports, customer analysis, and chat responses.
"""

import logging
import json
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from backend.config import settings

logger = logging.getLogger(__name__)

# Configure Gemini SDK
genai.configure(api_key=settings.gemini_api_key)


def _get_model(temperature: float = 0.7) -> genai.GenerativeModel:
    """Return a configured Gemini GenerativeModel instance."""
    return genai.GenerativeModel(
        model_name=settings.gemini_model,
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            top_p=0.95,
            top_k=40,
            max_output_tokens=8192,
        ),
    )


def _safe_call(prompt: str, temperature: float = 0.7) -> str:
    """
    Send a prompt to Gemini and return the text response.
    Handles errors gracefully.
    """
    try:
        model = _get_model(temperature)
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as exc:
        logger.error("Gemini API error: %s", exc)
        return f"[AI Error] Unable to generate response: {exc}"


# ── Public API ────────────────────────────────────────────────────────────────

def generate_response(user_message: str, context: Optional[str] = None) -> str:
    """
    General-purpose chat response.
    Combines optional context with the user's question.
    """
    system_context = (
        "You are SalesGenieAI, an expert AI Sales Analyst and CRM assistant. "
        "You help sales teams analyze performance, understand customers, "
        "predict outcomes, and improve business results. "
        "Be concise, data-driven, and actionable in your responses."
    )
    prompt = f"{system_context}\n\n"
    if context:
        prompt += f"Context:\n{context}\n\n"
    prompt += f"User: {user_message}\n\nAssistant:"
    return _safe_call(prompt, temperature=0.6)


def analyze_customer(customer_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep customer analysis: health score rationale, risks, opportunities.
    Returns structured JSON with keys: summary, health, risks, opportunities, recommendations.
    """
    prompt = f"""
You are a CRM expert analyzing a customer profile. Based on the data below, provide a detailed analysis.

Customer Data:
{json.dumps(customer_data, indent=2, default=str)}

Return a JSON object with these keys:
- "summary": 2-3 sentence executive summary
- "health_score": integer 0-100
- "health_label": one of ["Excellent", "Good", "Fair", "At Risk", "Critical"]
- "risks": list of strings describing churn or revenue risks
- "opportunities": list of strings describing upsell/cross-sell opportunities
- "recommendations": list of 3-5 actionable next steps
- "sentiment": one of ["Positive", "Neutral", "Negative"]
- "engagement_trend": one of ["Growing", "Stable", "Declining"]

Respond ONLY with the JSON object, no markdown.
"""
    raw = _safe_call(prompt, temperature=0.3)
    try:
        # Strip code fences if present
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        logger.warning("Could not parse customer analysis JSON, returning raw text.")
        return {"summary": raw, "error": "JSON parse failed"}


def generate_email(
    email_type: str,
    customer_data: Dict[str, Any],
    extra_context: Optional[str] = None,
) -> Dict[str, str]:
    """
    Generate a personalized email.
    Returns: {"subject": ..., "body_text": ..., "body_html": ..., "cta": ...}
    """
    prompt = f"""
You are an expert email marketing specialist for a B2B SaaS company.
Generate a highly personalized {email_type} email for the following customer.

Customer Profile:
{json.dumps(customer_data, indent=2, default=str)}

{f'Additional Context: {extra_context}' if extra_context else ''}

Rules:
- Use the customer's name and company name naturally
- Reference their purchase history or favorite products if available
- Keep the tone professional yet warm
- Include a clear, compelling CTA

Return a JSON object with:
- "subject": email subject line
- "preview_text": 1-line preview text (50 chars)
- "body_text": plain text email body
- "body_html": complete HTML email body with inline styles (responsive, professional design)
- "cta": call-to-action text
- "cta_url_placeholder": suggested CTA URL pattern

Respond ONLY with the JSON object.
"""
    raw = _safe_call(prompt, temperature=0.8)
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"subject": "Follow-up from SalesGenieAI", "body_text": raw, "body_html": f"<p>{raw}</p>", "cta": "Contact Us"}


def generate_whatsapp_message(
    message_type: str,
    customer_data: Dict[str, Any],
    extra_context: Optional[str] = None,
) -> Dict[str, str]:
    """
    Generate a personalized WhatsApp message.
    Returns: {"message": ..., "emoji_enhanced": ...}
    """
    prompt = f"""
You are a WhatsApp communication specialist for a sales team.
Generate a personalized {message_type} WhatsApp message for this customer.

Customer Profile:
{json.dumps(customer_data, indent=2, default=str)}

{f'Additional Context: {extra_context}' if extra_context else ''}

Rules:
- Keep it concise (under 300 characters for main message)
- Use the customer's first name
- Include 1-2 relevant emojis
- End with a clear next action or question
- Tone: friendly and professional

Return JSON with:
- "message": the WhatsApp message text
- "emoji_enhanced": version with strategic emoji placement

Respond ONLY with the JSON object.
"""
    raw = _safe_call(prompt, temperature=0.7)
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"message": raw, "emoji_enhanced": raw}


def generate_sales_report(
    sales_data: Dict[str, Any],
    period: str = "monthly",
) -> Dict[str, Any]:
    """
    Generate an AI-written sales performance report with insights.
    """
    prompt = f"""
You are a senior Sales Analyst writing an executive {period} sales report.

Sales Data:
{json.dumps(sales_data, indent=2, default=str)}

Generate a comprehensive report JSON with:
- "executive_summary": 3-4 sentence overview for C-suite
- "performance_highlights": list of 3 positive achievements
- "concerns": list of 2-3 areas needing attention
- "revenue_analysis": paragraph analyzing revenue trends
- "customer_analysis": paragraph on customer behavior
- "product_analysis": paragraph on product performance
- "team_analysis": paragraph on sales team performance
- "forecast_commentary": brief outlook for next period
- "action_items": list of 5 specific recommended actions with owner (e.g., "Sales Manager: ...")
- "kpi_scores": dict of KPI names to scores 0-100

Respond ONLY with the JSON object.
"""
    raw = _safe_call(prompt, temperature=0.4)
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"executive_summary": raw}


def generate_business_insight(
    analysis_data: Dict[str, Any],
    insight_type: str = "general",
) -> Dict[str, Any]:
    """
    Generate explainable AI business insights with WHAT/WHY/IMPACT/ACTION structure.
    """
    prompt = f"""
You are an AI Business Intelligence Analyst. Analyze this data and provide deep business insights.

Analysis Type: {insight_type}
Data:
{json.dumps(analysis_data, indent=2, default=str)}

For each insight, follow this structure:
- what_happened: Clear description of the observed pattern/event
- why_it_happened: Root cause analysis with business reasoning
- business_impact: Quantified or qualified impact on revenue/growth
- recommended_action: Specific, actionable recommendation
- priority: "Critical" | "High" | "Medium" | "Low"
- confidence: percentage 0-100

Return JSON:
{{
  "insights": [list of 5 insight objects with above fields],
  "overall_health": "Excellent" | "Good" | "Fair" | "Poor",
  "top_opportunity": "single most important opportunity",
  "top_risk": "single most critical risk",
  "strategic_recommendation": "1-2 paragraph strategic recommendation"
}}

Respond ONLY with the JSON object.
"""
    raw = _safe_call(prompt, temperature=0.5)
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"insights": [], "strategic_recommendation": raw}


def answer_sales_question(
    question: str,
    data_context: Dict[str, Any],
) -> str:
    """
    Answer a natural language question about sales data.
    Used by the chatbot interface.
    """
    prompt = f"""
You are SalesGenieAI, an expert AI Sales Analyst. A user has asked a question about their sales data.

Available Data Summary:
{json.dumps(data_context, indent=2, default=str)}

User Question: {question}

Answer the question directly and concisely. If you can compute exact numbers from the data, do so.
If you need to make assumptions, state them clearly.
Format your response clearly — use bullet points or tables where helpful.
End with 1 actionable recommendation.
"""
    return _safe_call(prompt, temperature=0.4)


def generate_lead_insight(lead_data: Dict[str, Any]) -> Dict[str, Any]:
    """Generate AI-powered insight for a specific lead."""
    prompt = f"""
Analyze this sales lead and provide scoring rationale and conversion strategy.

Lead Data:
{json.dumps(lead_data, indent=2, default=str)}

Return JSON:
{{
  "conversion_probability": integer 0-100,
  "score_label": "Cold" | "Warm" | "Hot" | "Very Hot",
  "key_buying_signals": list of strings,
  "objection_risks": list of strings,
  "recommended_approach": string,
  "next_best_action": string,
  "estimated_deal_size": string,
  "urgency": "Low" | "Medium" | "High" | "Urgent"
}}

Respond ONLY with the JSON.
"""
    raw = _safe_call(prompt, temperature=0.4)
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"conversion_probability": 50, "score_label": "Warm", "recommended_approach": raw}
