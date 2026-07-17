"""
SalesGenieAI - Database Layer
Provides unified CRUD operations over Firebase Firestore.
Also includes PostgreSQL SQLAlchemy engine for optional relational storage.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Type
from uuid import uuid4

from google.cloud.firestore_v1.base_query import FieldFilter

from backend.firebase_config import get_firestore, Collections

logger = logging.getLogger(__name__)


# ── Generic Firestore CRUD ────────────────────────────────────────────────────

class FirestoreDB:
    """Generic CRUD helper for any Firestore collection."""

    def __init__(self, collection_name: str):
        self.collection_name = collection_name

    def _col(self):
        return get_firestore().collection(self.collection_name)

    def create(self, data: Dict[str, Any], doc_id: Optional[str] = None) -> Dict[str, Any]:
        """Insert a new document. Auto-generates ID if not provided."""
        doc_id = doc_id or str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        data.update({"id": doc_id, "created_at": now, "updated_at": now})
        self._col().document(doc_id).set(data)
        logger.debug("Created doc %s in %s", doc_id, self.collection_name)
        return data

    def get(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single document by ID."""
        doc = self._col().document(doc_id).get()
        return doc.to_dict() if doc.exists else None

    def update(self, doc_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Partial update (merge) an existing document."""
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._col().document(doc_id).update(data)
        return self.get(doc_id) or {}

    def delete(self, doc_id: str) -> bool:
        """Soft-delete by marking is_deleted=True."""
        self._col().document(doc_id).update({
            "is_deleted": True,
            "deleted_at": datetime.now(timezone.utc).isoformat(),
        })
        return True

    def hard_delete(self, doc_id: str) -> bool:
        """Permanently remove a document."""
        self._col().document(doc_id).delete()
        return True

    def list_all(self, limit: int = 100, filters: Optional[List] = None) -> List[Dict[str, Any]]:
        """
        List documents with optional filters.
        filters format: [("field", "operator", value), ...]
        """
        query = self._col().where(filter=FieldFilter("is_deleted", "!=", True))
        if filters:
            for field, op, val in filters:
                query = query.where(filter=FieldFilter(field, op, val))
        query = query.limit(limit)
        return [doc.to_dict() for doc in query.stream()]

    def query(self, field: str, operator: str, value: Any) -> List[Dict[str, Any]]:
        """Simple field-based query."""
        docs = self._col().where(filter=FieldFilter(field, operator, value)).stream()
        return [d.to_dict() for d in docs]

    def count(self) -> int:
        """Approximate document count via aggregation."""
        agg = self._col().count().get()
        return agg[0][0].value if agg else 0


# ── Pre-built collection instances ───────────────────────────────────────────

customers_db = FirestoreDB(Collections.CUSTOMERS)
leads_db = FirestoreDB(Collections.LEADS)
opportunities_db = FirestoreDB(Collections.OPPORTUNITIES)
sales_db = FirestoreDB(Collections.SALES)
products_db = FirestoreDB(Collections.PRODUCTS)
comm_logs_db = FirestoreDB(Collections.COMMUNICATION_LOGS)
reports_db = FirestoreDB(Collections.REPORTS)
notifications_db = FirestoreDB(Collections.NOTIFICATIONS)
analytics_cache_db = FirestoreDB(Collections.ANALYTICS_CACHE)


# ── Batch operations ──────────────────────────────────────────────────────────

def batch_create(collection_name: str, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Insert multiple documents using a Firestore batch write."""
    db = get_firestore()
    batch = db.batch()
    col = db.collection(collection_name)
    created = []
    now = datetime.now(timezone.utc).isoformat()

    for record in records:
        doc_id = record.get("id") or str(uuid4())
        record.update({"id": doc_id, "created_at": now, "updated_at": now})
        batch.set(col.document(doc_id), record)
        created.append(record)

    batch.commit()
    logger.info("Batch-created %d docs in %s", len(created), collection_name)
    return created


def paginate(collection_name: str, page: int = 1, page_size: int = 20) -> Dict[str, Any]:
    """Simple cursor-based pagination."""
    col = get_firestore().collection(collection_name)
    query = col.order_by("created_at").limit(page_size)

    if page > 1:
        # Offset simulation (Firestore doesn't support OFFSET, use cursor in production)
        all_docs = col.order_by("created_at").limit((page - 1) * page_size).stream()
        docs_list = list(all_docs)
        if docs_list:
            last_doc = docs_list[-1]
            query = col.order_by("created_at").start_after(last_doc).limit(page_size)

    results = [d.to_dict() for d in query.stream()]
    return {
        "page": page,
        "page_size": page_size,
        "results": results,
        "count": len(results),
    }
