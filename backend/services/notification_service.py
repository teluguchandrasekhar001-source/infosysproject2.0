"""
SalesGenieAI - Notification & Automation Service
Handles real-time automated triggers:
  - Inactive customer reactivation
  - VIP upgrade notifications
  - Post-purchase product recommendations
  - Overdue payment reminders
  - Birthday greetings
  - Scheduled campaign automation

Uses APScheduler for background job scheduling.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from backend.database import customers_db, notifications_db
from backend.ai.email_agent import email_agent
from backend.ai.whatsapp_agent import whatsapp_agent
from backend.crm.customer_management import bulk_update_segments

logger = logging.getLogger(__name__)

scheduler = BackgroundScheduler(timezone="UTC")


# ── Trigger Rules ─────────────────────────────────────────────────────────────

def check_inactive_customers() -> None:
    """
    Trigger: Customer inactive for 90+ days → send reactivation email.
    Runs daily at 9:00 AM UTC.
    """
    logger.info("Automation: checking inactive customers...")
    customers = customers_db.list_all(limit=5000)
    now = datetime.now(timezone.utc)
    reactivated = 0

    for customer in customers:
        last_purchase = customer.get("last_purchase_date") or customer.get("updated_at", "")
        if not last_purchase:
            continue

        try:
            lp_dt = datetime.fromisoformat(str(last_purchase).replace("Z", "+00:00"))
            if not lp_dt.tzinfo:
                lp_dt = lp_dt.replace(tzinfo=timezone.utc)
            days_inactive = (now - lp_dt).days
        except (ValueError, TypeError):
            continue

        if days_inactive >= 90 and not customer.get("reactivation_sent"):
            try:
                email_agent.generate_and_send("reactivation", customer["id"])
                customers_db.update(customer["id"], {
                    "reactivation_sent": True,
                    "reactivation_sent_at": now.isoformat(),
                })
                _log_notification(customer["id"], "reactivation_email", "email",
                                   f"Inactive {days_inactive} days — reactivation email sent")
                reactivated += 1
            except Exception as exc:
                logger.error("Reactivation email failed for %s: %s", customer.get("name"), exc)

    logger.info("Automation: sent %d reactivation emails", reactivated)


def check_vip_upgrades() -> None:
    """
    Trigger: Customer segment changed to VIP → send appreciation message.
    Runs every 6 hours.
    """
    logger.info("Automation: checking VIP upgrades...")
    customers = customers_db.list_all(limit=5000)

    for customer in customers:
        if (
            customer.get("segment") == "VIP"
            and not customer.get("vip_appreciation_sent")
            and float(customer.get("total_revenue", 0)) > 0
        ):
            try:
                email_agent.generate_and_send("vip_appreciation", customer["id"])
                whatsapp_agent.send_personalized_message("vip_notification", customer["id"])
                customers_db.update(customer["id"], {"vip_appreciation_sent": True})
                _log_notification(customer["id"], "vip_upgrade", "email+whatsapp",
                                   "VIP upgrade appreciation sent")
            except Exception as exc:
                logger.error("VIP notification failed for %s: %s", customer.get("name"), exc)


def check_birthdays() -> None:
    """
    Trigger: Customer birthday today → send personalized birthday wishes.
    Runs daily at 8:00 AM UTC.
    """
    logger.info("Automation: checking birthdays...")
    customers = customers_db.list_all(limit=5000)
    today = datetime.now(timezone.utc)
    wishes_sent = 0

    for customer in customers:
        dob = customer.get("date_of_birth", "")
        if not dob:
            continue
        try:
            dob_dt = datetime.fromisoformat(str(dob)[:10])
            if dob_dt.month == today.month and dob_dt.day == today.day:
                email_agent.generate_and_send("birthday_wishes", customer["id"])
                if customer.get("phone"):
                    whatsapp_agent.send_personalized_message("birthday_wishes", customer["id"])
                _log_notification(customer["id"], "birthday_wishes", "email+whatsapp", "Birthday wishes sent")
                wishes_sent += 1
        except Exception as exc:
            logger.debug("Birthday check error for %s: %s", customer.get("name"), exc)

    logger.info("Automation: sent %d birthday wishes", wishes_sent)


def check_payment_reminders() -> None:
    """
    Trigger: Payment overdue > 7 days → send payment reminder.
    Runs daily at 10:00 AM UTC.
    """
    logger.info("Automation: checking payment reminders...")
    customers = customers_db.list_all(limit=5000)
    now = datetime.now(timezone.utc)
    reminders_sent = 0

    for customer in customers:
        due_date_str = customer.get("payment_due_date", "")
        if not due_date_str or customer.get("payment_status") == "paid":
            continue
        try:
            due_date = datetime.fromisoformat(str(due_date_str).replace("Z", "+00:00"))
            if not due_date.tzinfo:
                due_date = due_date.replace(tzinfo=timezone.utc)
            days_overdue = (now - due_date).days
            if days_overdue > 7:
                email_agent.generate_and_send("payment_reminder", customer["id"],
                                               extra_context=f"Payment overdue by {days_overdue} days")
                _log_notification(customer["id"], "payment_reminder", "email",
                                   f"Payment overdue {days_overdue} days")
                reminders_sent += 1
        except Exception as exc:
            logger.debug("Payment reminder error for %s: %s", customer.get("name"), exc)

    logger.info("Automation: sent %d payment reminders", reminders_sent)


def send_post_purchase_recommendations() -> None:
    """
    Trigger: New purchase → recommend related products 24 hours later.
    Runs every 4 hours.
    """
    logger.info("Automation: sending post-purchase recommendations...")
    from backend.database import sales_db
    from backend.ml.recommendation import recommendation_engine

    recent_sales = sales_db.list_all(limit=200)
    now = datetime.now(timezone.utc)
    threshold = now - timedelta(hours=28)  # 24h window with 4h buffer
    lower_bound = now - timedelta(hours=24)
    sent = 0

    recommendation_engine.load()

    for sale in recent_sales:
        sale_time_str = sale.get("created_at", "")
        if not sale_time_str:
            continue
        try:
            sale_time = datetime.fromisoformat(sale_time_str.replace("Z", "+00:00"))
            if not sale_time.tzinfo:
                sale_time = sale_time.replace(tzinfo=timezone.utc)

            if lower_bound <= sale_time <= now and not sale.get("recommendation_sent"):
                customer_id = sale.get("customer_id")
                if customer_id:
                    email_agent.generate_and_send("product_recommendation", customer_id)
                    sales_db.update(sale["id"], {"recommendation_sent": True})
                    _log_notification(customer_id, "post_purchase_recommendation", "email",
                                       "Post-purchase product recommendation sent")
                    sent += 1
        except Exception as exc:
            logger.debug("Post-purchase recommendation error: %s", exc)

    logger.info("Automation: sent %d post-purchase recommendations", sent)


def run_daily_segmentation() -> None:
    """Re-segment all customers daily to keep data fresh."""
    logger.info("Automation: running daily segmentation...")
    try:
        result = bulk_update_segments()
        logger.info("Segmentation complete: %s customers updated", result.get("updated"))
    except Exception as exc:
        logger.error("Daily segmentation failed: %s", exc)


def _log_notification(
    customer_id: str,
    notification_type: str,
    channel: str,
    message: str,
) -> None:
    """Store notification log in Firestore."""
    notifications_db.create({
        "customer_id": customer_id,
        "type": notification_type,
        "channel": channel,
        "message": message,
        "sent_at": datetime.now(timezone.utc).isoformat(),
        "automated": True,
    })


# ── Scheduler Setup ───────────────────────────────────────────────────────────

def start_scheduler() -> None:
    """Register all automation jobs and start the scheduler."""
    if scheduler.running:
        logger.info("Scheduler already running.")
        return

    # Daily at 9:00 AM UTC
    scheduler.add_job(check_inactive_customers, CronTrigger(hour=9, minute=0), id="inactive_check")
    # Daily at 8:00 AM UTC
    scheduler.add_job(check_birthdays, CronTrigger(hour=8, minute=0), id="birthday_check")
    # Daily at 10:00 AM UTC
    scheduler.add_job(check_payment_reminders, CronTrigger(hour=10, minute=0), id="payment_reminder")
    # Every 6 hours
    scheduler.add_job(check_vip_upgrades, IntervalTrigger(hours=6), id="vip_check")
    # Every 4 hours
    scheduler.add_job(send_post_purchase_recommendations, IntervalTrigger(hours=4), id="post_purchase_rec")
    # Daily at 2:00 AM UTC (low traffic)
    scheduler.add_job(run_daily_segmentation, CronTrigger(hour=2, minute=0), id="daily_segmentation")

    scheduler.start()
    logger.info("SalesGenieAI automation scheduler started with %d jobs.", len(scheduler.get_jobs()))


def stop_scheduler() -> None:
    """Gracefully stop the scheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped.")


def get_scheduler_status() -> Dict[str, Any]:
    """Return current scheduler state and job list."""
    jobs = []
    if scheduler.running:
        for job in scheduler.get_jobs():
            jobs.append({
                "id": job.id,
                "name": job.name,
                "next_run": str(job.next_run_time) if job.next_run_time else "N/A",
            })

    return {
        "running": scheduler.running,
        "job_count": len(jobs),
        "jobs": jobs,
    }


def trigger_automation_manually(automation_type: str) -> Dict[str, Any]:
    """Manually trigger an automation for testing purposes."""
    actions = {
        "inactive": check_inactive_customers,
        "birthdays": check_birthdays,
        "payments": check_payment_reminders,
        "vip": check_vip_upgrades,
        "recommendations": send_post_purchase_recommendations,
        "segmentation": run_daily_segmentation,
    }

    action = actions.get(automation_type)
    if not action:
        return {"error": f"Unknown automation type. Options: {list(actions.keys())}"}

    try:
        action()
        return {"success": True, "triggered": automation_type, "timestamp": datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
