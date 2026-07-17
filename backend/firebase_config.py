"""
SalesGenieAI - Firebase Configuration & Initialization
Handles Firebase Admin SDK setup for Firestore and Realtime Database.
"""

import os
import logging
from typing import Optional
import firebase_admin
from firebase_admin import credentials, firestore, db as rtdb, auth
from backend.config import settings

logger = logging.getLogger(__name__)

# Global references
_firebase_app: Optional[firebase_admin.App] = None
_firestore_client = None
_rtdb_client = None


def initialize_firebase() -> firebase_admin.App:
    """Initialize Firebase Admin SDK. Safe to call multiple times."""
    global _firebase_app, _firestore_client, _rtdb_client

    if _firebase_app is not None:
        return _firebase_app

    try:
        # Resolve path relative to the project root (one level above backend/)
        raw_path = settings.google_application_credentials
        if not os.path.isabs(raw_path):
            # Project root = two levels up from this file (backend/firebase_config.py)
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cred_path = os.path.join(project_root, raw_path)
        else:
            cred_path = raw_path

        if os.path.exists(cred_path):
            cred = credentials.Certificate(cred_path)
        else:
            # Fallback: use Application Default Credentials
            logger.warning(
                "Service account file not found at '%s'. "
                "Falling back to Application Default Credentials.",
                cred_path,
            )
            cred = credentials.ApplicationDefault()

        _firebase_app = firebase_admin.initialize_app(
            cred,
            {
                "projectId": settings.firebase_project_id,
                "databaseURL": settings.firebase_database_url,
                "storageBucket": settings.firebase_storage_bucket,
            },
        )
        _firestore_client = firestore.client()
        logger.info("Firebase initialized successfully (project: %s)", settings.firebase_project_id)
        return _firebase_app

    except Exception as exc:
        logger.error("Firebase initialization failed: %s", exc)
        raise


def get_firestore():
    """Return Firestore client, initializing Firebase if needed."""
    global _firestore_client
    if _firestore_client is None:
        initialize_firebase()
    return _firestore_client


def get_rtdb():
    """Return Realtime Database reference."""
    return rtdb.reference("/")


def get_auth():
    """Return Firebase Auth module."""
    if not firebase_admin._apps:
        initialize_firebase()
    return auth


# ── Firestore collection helpers ──────────────────────────────────────────────

class Collections:
    """Firestore collection name constants."""
    USERS = "users"
    CUSTOMERS = "customers"
    LEADS = "leads"
    OPPORTUNITIES = "opportunities"
    SALES = "sales"
    PRODUCTS = "products"
    COMMUNICATION_LOGS = "communication_logs"
    REPORTS = "reports"
    ML_MODELS = "ml_models"
    NOTIFICATIONS = "notifications"
    ANALYTICS_CACHE = "analytics_cache"


def get_collection(name: str):
    """Return a Firestore CollectionReference by name."""
    db = get_firestore()
    return db.collection(name)
