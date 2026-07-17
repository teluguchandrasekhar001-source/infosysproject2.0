"""
SalesGenieAI - Product Recommendation Engine
Generates product recommendations using:
- Collaborative Filtering (user-item matrix)
- Content-Based Filtering (product similarity)
- Hybrid approach for production use
Supports: similar products, upsell, cross-sell suggestions.
"""

import logging
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from backend.database import sales_db, products_db, customers_db
from backend.config import settings

logger = logging.getLogger(__name__)

CF_MODEL_PATH = os.path.join(settings.models_dir, "cf_model.pkl")
CB_MODEL_PATH = os.path.join(settings.models_dir, "cb_model.pkl")


# ── Collaborative Filtering ───────────────────────────────────────────────────

class CollaborativeFilter:
    """
    User-Item Collaborative Filtering using cosine similarity.
    Recommends products that similar customers purchased.
    """

    def __init__(self):
        self.user_item_matrix: Optional[pd.DataFrame] = None
        self.user_similarity: Optional[np.ndarray] = None
        self.item_similarity: Optional[np.ndarray] = None
        self.products: Optional[pd.DataFrame] = None

    def fit(self, sales_records: List[Dict[str, Any]], products: List[Dict[str, Any]]) -> None:
        """Build user-item matrix and compute similarity matrices."""
        if not sales_records:
            logger.warning("No sales records for collaborative filtering.")
            return

        sales_df = pd.DataFrame(sales_records)
        required = {"customer_id", "product_id"}
        if not required.issubset(sales_df.columns):
            logger.warning("Sales data missing customer_id or product_id columns.")
            return

        sales_df["amount"] = pd.to_numeric(sales_df.get("amount", 1), errors="coerce").fillna(1)

        # Build user-item interaction matrix
        self.user_item_matrix = sales_df.pivot_table(
            index="customer_id",
            columns="product_id",
            values="amount",
            aggfunc="sum",
            fill_value=0,
        )

        # Normalize rows
        scaler = MinMaxScaler()
        matrix_scaled = scaler.fit_transform(self.user_item_matrix)

        # Compute similarities
        self.user_similarity = cosine_similarity(matrix_scaled)
        self.item_similarity = cosine_similarity(matrix_scaled.T)
        self.products = pd.DataFrame(products) if products else pd.DataFrame()

        logger.info(
            "CF model built: %d users × %d products",
            self.user_item_matrix.shape[0],
            self.user_item_matrix.shape[1],
        )

    def recommend_for_user(self, customer_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Recommend products for a specific customer."""
        if self.user_item_matrix is None:
            return []
        if customer_id not in self.user_item_matrix.index:
            return self._popular_products(top_n)

        user_idx = self.user_item_matrix.index.get_loc(customer_id)
        sim_scores = self.user_similarity[user_idx]

        # Get top similar users (excluding self)
        similar_users = np.argsort(sim_scores)[::-1][1:11]
        similar_user_ids = self.user_item_matrix.index[similar_users]

        # Products bought by similar users but not by this customer
        customer_products = set(
            self.user_item_matrix.loc[customer_id][self.user_item_matrix.loc[customer_id] > 0].index
        )
        candidate_scores: Dict[str, float] = {}

        for uid in similar_user_ids:
            user_data = self.user_item_matrix.loc[uid]
            for product_id, score in user_data[user_data > 0].items():
                if product_id not in customer_products:
                    candidate_scores[product_id] = candidate_scores.get(product_id, 0) + score

        if not candidate_scores:
            return self._popular_products(top_n)

        top_products = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return self._enrich_products(top_products)

    def recommend_similar_products(self, product_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Find products frequently bought together (item-item CF)."""
        if self.user_item_matrix is None:
            return []
        if product_id not in self.user_item_matrix.columns:
            return []

        product_idx = self.user_item_matrix.columns.get_loc(product_id)
        sim_scores = self.item_similarity[product_idx]

        similar_indices = np.argsort(sim_scores)[::-1][1:top_n + 1]
        similar_products = self.user_item_matrix.columns[similar_indices]

        return self._enrich_products([(p, float(sim_scores[i])) for i, p in zip(similar_indices, similar_products)])

    def _popular_products(self, top_n: int = 5) -> List[Dict[str, Any]]:
        """Fallback: return most popular products."""
        if self.user_item_matrix is None:
            return []
        popularity = self.user_item_matrix.sum(axis=0).nlargest(top_n)
        return self._enrich_products([(p, float(s)) for p, s in popularity.items()])

    def _enrich_products(self, products_scores: List[tuple]) -> List[Dict[str, Any]]:
        """Attach product metadata to recommendation results."""
        results = []
        for product_id, score in products_scores:
            prod_info = {"product_id": product_id, "score": round(float(score), 4)}
            if self.products is not None and not self.products.empty:
                match = self.products[self.products["id"] == product_id]
                if not match.empty:
                    prod_info.update(match.iloc[0].to_dict())
            results.append(prod_info)
        return results


# ── Content-Based Filtering ───────────────────────────────────────────────────

class ContentBasedFilter:
    """
    Content-Based Filtering using TF-IDF on product attributes.
    Recommends products with similar descriptions/categories.
    """

    def __init__(self):
        self.tfidf_matrix = None
        self.product_ids: List[str] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))

    def fit(self, products: List[Dict[str, Any]]) -> None:
        """Build TF-IDF representation of product catalog."""
        if not products:
            return

        df = pd.DataFrame(products)

        # Build text corpus from product attributes
        text_cols = ["name", "description", "category", "tags", "features"]
        available = [c for c in text_cols if c in df.columns]

        if not available:
            logger.warning("No text columns found in products for content-based filtering.")
            return

        df["content"] = df[available].fillna("").astype(str).apply(" ".join, axis=1)
        self.product_ids = df["id"].tolist() if "id" in df.columns else df.index.astype(str).tolist()

        self.tfidf_matrix = self.vectorizer.fit_transform(df["content"])
        logger.info("Content-based model built for %d products", len(products))

    def recommend_similar(self, product_id: str, top_n: int = 5) -> List[Dict[str, Any]]:
        """Find content-similar products to a given product."""
        if self.tfidf_matrix is None:
            return []
        if product_id not in self.product_ids:
            return []

        idx = self.product_ids.index(product_id)
        similarity = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).flatten()
        similar_indices = np.argsort(similarity)[::-1][1:top_n + 1]

        return [
            {
                "product_id": self.product_ids[i],
                "similarity_score": round(float(similarity[i]), 4),
            }
            for i in similar_indices
        ]

    def recommend_by_preferences(
        self, purchased_product_ids: List[str], top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """Recommend products based on a customer's purchase history."""
        if self.tfidf_matrix is None:
            return []

        valid_ids = [p for p in purchased_product_ids if p in self.product_ids]
        if not valid_ids:
            return []

        # Average TF-IDF vector of purchased products
        indices = [self.product_ids.index(p) for p in valid_ids]
        user_profile = np.asarray(self.tfidf_matrix[indices].mean(axis=0))
        similarity = cosine_similarity(user_profile, self.tfidf_matrix).flatten()

        # Exclude already purchased
        for i in indices:
            similarity[i] = -1

        top_indices = np.argsort(similarity)[::-1][:top_n]
        return [
            {
                "product_id": self.product_ids[i],
                "similarity_score": round(float(similarity[i]), 4),
            }
            for i in top_indices
        ]


# ── Recommendation Manager ────────────────────────────────────────────────────

class RecommendationEngine:
    """Hybrid recommendation system combining CF + Content-Based."""

    def __init__(self):
        self.cf = CollaborativeFilter()
        self.cb = ContentBasedFilter()
        self._trained = False

    def train(self) -> Dict[str, Any]:
        """Load data from Firestore and train both models."""
        sales = sales_db.list_all(limit=5000)
        products = products_db.list_all(limit=500)

        self.cf.fit(sales, products)
        self.cb.fit(products)
        self._trained = True

        os.makedirs(settings.models_dir, exist_ok=True)
        with open(CF_MODEL_PATH, "wb") as f:
            pickle.dump(self.cf, f)
        with open(CB_MODEL_PATH, "wb") as f:
            pickle.dump(self.cb, f)

        logger.info("Recommendation engine trained successfully.")
        return {
            "status": "success",
            "cf_users": len(self.cf.user_item_matrix) if self.cf.user_item_matrix is not None else 0,
            "cf_products": self.cf.user_item_matrix.shape[1] if self.cf.user_item_matrix is not None else 0,
            "cb_products": len(self.cb.product_ids),
        }

    def load(self) -> bool:
        """Load pre-trained models from disk."""
        try:
            if os.path.exists(CF_MODEL_PATH):
                with open(CF_MODEL_PATH, "rb") as f:
                    self.cf = pickle.load(f)
            if os.path.exists(CB_MODEL_PATH):
                with open(CB_MODEL_PATH, "rb") as f:
                    self.cb = pickle.load(f)
            self._trained = True
            return True
        except Exception as exc:
            logger.error("Failed to load recommendation models: %s", exc)
            return False

    def get_recommendations(
        self,
        customer_id: str,
        recommendation_type: str = "all",
        top_n: int = 5,
    ) -> Dict[str, Any]:
        """
        Get personalized recommendations for a customer.

        recommendation_type: 'collaborative' | 'content' | 'upsell' | 'all'
        """
        if not self._trained:
            self.load()

        customer = customers_db.get(customer_id)
        if not customer:
            return {"error": f"Customer {customer_id} not found"}

        # Get customer's purchase history
        customer_sales = sales_db.query("customer_id", "==", customer_id)
        purchased_ids = [s.get("product_id") for s in customer_sales if s.get("product_id")]

        results: Dict[str, Any] = {
            "customer_id": customer_id,
            "customer_name": customer.get("name"),
        }

        if recommendation_type in ("collaborative", "all"):
            results["collaborative"] = self.cf.recommend_for_user(customer_id, top_n)

        if recommendation_type in ("content", "all") and purchased_ids:
            results["content_based"] = self.cb.recommend_by_preferences(purchased_ids, top_n)

        if recommendation_type in ("upsell", "all"):
            results["upsell"] = self._get_upsell(customer, purchased_ids, top_n)

        if recommendation_type in ("cross_sell", "all") and purchased_ids:
            results["cross_sell"] = self.cf.recommend_similar_products(purchased_ids[-1], top_n)

        return results

    def _get_upsell(
        self, customer: Dict[str, Any], purchased_ids: List[str], top_n: int
    ) -> List[Dict[str, Any]]:
        """
        Upsell: recommend higher-tier / premium products.
        Products with higher price than customer's average spend.
        """
        customer_sales = sales_db.query("customer_id", "==", customer.get("id", ""))
        amounts = [float(s.get("amount", 0)) for s in customer_sales if s.get("amount")]
        avg_spend = np.mean(amounts) if amounts else 0

        all_products = products_db.list_all(limit=200)
        upsell = [
            p for p in all_products
            if float(p.get("price", 0)) > avg_spend * 1.2
            and p.get("id") not in purchased_ids
        ]
        return sorted(upsell, key=lambda x: float(x.get("price", 0)))[:top_n]


# Singleton
recommendation_engine = RecommendationEngine()
