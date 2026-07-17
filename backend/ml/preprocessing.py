"""
SalesGenieAI - ML Data Preprocessing Pipeline
Handles data ingestion, cleaning, feature engineering,
and train/test splitting for all ML models.
"""

import logging
import os
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

CUSTOMER_FEATURES = [
    "age", "days_since_last_purchase", "total_orders", "total_revenue",
    "avg_order_value", "support_tickets", "login_frequency",
    "email_open_rate", "days_since_signup", "product_categories_count",
]

LEAD_FEATURES = [
    "company_size", "industry_score", "budget_range", "engagement_score",
    "email_opens", "website_visits", "demo_requested", "referral_source_score",
    "days_in_pipeline", "followup_count",
]

SALES_FEATURES = [
    "month", "day_of_week", "quarter", "is_holiday",
    "days_since_last_sale", "rolling_avg_7d", "rolling_avg_30d",
    "product_category_count", "active_leads",
]


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_csv(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with basic validation."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    df = pd.read_csv(file_path, low_memory=False)
    logger.info("Loaded CSV: %s | Shape: %s", file_path, df.shape)
    return df


def load_from_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of Firestore document dicts to a DataFrame."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    logger.info("Loaded %d records into DataFrame", len(df))
    return df


def load_json(file_path: str) -> pd.DataFrame:
    """Load JSON file into DataFrame."""
    with open(file_path, "r") as f:
        data = json.load(f)
    return pd.DataFrame(data if isinstance(data, list) else [data])


# ── Data Cleaning ─────────────────────────────────────────────────────────────

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Comprehensive data cleaning:
    - Remove duplicates
    - Handle missing values
    - Fix data types
    - Remove outliers (IQR method)
    - Standardize column names
    """
    original_shape = df.shape
    df = df.copy()

    # Standardize column names
    df.columns = [c.lower().strip().replace(" ", "_").replace("-", "_") for c in df.columns]

    # Drop fully empty rows/cols
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    # Remove duplicate rows
    df.drop_duplicates(inplace=True)

    # Parse date columns
    for col in df.columns:
        if "date" in col or "time" in col or "at" in col.split("_"):
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
            except Exception:
                pass

    # Convert obvious numeric strings
    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col].str.replace(",", "").str.strip(), errors="coerce")
        if converted.notna().sum() / max(len(df), 1) > 0.7:
            df[col] = converted

    # Remove outliers from numeric columns using IQR
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        df[col] = df[col].clip(lower=q1, upper=q99)

    logger.info("Cleaned DataFrame: %s → %s", original_shape, df.shape)
    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    categorical_strategy: str = "most_frequent",
) -> pd.DataFrame:
    """
    Impute missing values.
    Numeric columns: mean/median/constant
    Categorical columns: most_frequent/constant
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if numeric_cols:
        num_imputer = SimpleImputer(strategy=strategy)
        df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

    if cat_cols:
        cat_imputer = SimpleImputer(strategy=categorical_strategy, fill_value="Unknown")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for customer ML models."""
    df = df.copy()
    now = pd.Timestamp.now(tz="UTC")

    # Days since last purchase
    if "last_purchase_date" in df.columns:
        df["days_since_last_purchase"] = (
            now - pd.to_datetime(df["last_purchase_date"], errors="coerce", utc=True)
        ).dt.days.fillna(999)

    # Days since signup
    if "created_at" in df.columns:
        df["days_since_signup"] = (
            now - pd.to_datetime(df["created_at"], errors="coerce", utc=True)
        ).dt.days.fillna(0)

    # Average order value
    if "total_revenue" in df.columns and "total_orders" in df.columns:
        df["avg_order_value"] = df["total_revenue"] / df["total_orders"].replace(0, 1)

    # Revenue per day (intensity)
    if "total_revenue" in df.columns and "days_since_signup" in df.columns:
        df["revenue_per_day"] = df["total_revenue"] / df["days_since_signup"].replace(0, 1)

    # Purchase frequency (orders per month)
    if "total_orders" in df.columns and "days_since_signup" in df.columns:
        df["purchase_frequency"] = (
            df["total_orders"] / (df["days_since_signup"] / 30).replace(0, 1)
        )

    # Recency score (higher = more recent)
    if "days_since_last_purchase" in df.columns:
        df["recency_score"] = 1 / (1 + df["days_since_last_purchase"] / 30)

    return df


def engineer_sales_features(df: pd.DataFrame, date_col: str = "sale_date") -> pd.DataFrame:
    """Create time-series features for sales forecasting."""
    df = df.copy()

    if date_col in df.columns:
        dt = pd.to_datetime(df[date_col], errors="coerce", utc=True)
        df["month"] = dt.dt.month
        df["day_of_week"] = dt.dt.dayofweek
        df["day_of_month"] = dt.dt.day
        df["quarter"] = dt.dt.quarter
        df["year"] = dt.dt.year
        df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
        df["is_month_end"] = dt.dt.is_month_end.astype(int)
        df["is_quarter_end"] = dt.dt.is_quarter_end.astype(int)

    # Rolling averages on amount
    if "amount" in df.columns:
        df = df.sort_values(date_col) if date_col in df.columns else df
        df["rolling_avg_7d"] = df["amount"].rolling(7, min_periods=1).mean()
        df["rolling_avg_30d"] = df["amount"].rolling(30, min_periods=1).mean()
        df["rolling_std_7d"] = df["amount"].rolling(7, min_periods=1).std().fillna(0)

    return df


def encode_categoricals(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Label encode categorical columns.
    Returns encoded DataFrame and dict of fitted encoders.
    """
    df = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    target_cols = columns or df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in target_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        logger.debug("Encoded column: %s | Classes: %d", col, len(le.classes_))

    return df, encoders


def scale_features(
    X: pd.DataFrame,
    method: str = "standard",
) -> Tuple[np.ndarray, Any]:
    """
    Scale feature matrix.
    method: 'standard' (z-score) or 'minmax' (0-1)
    Returns scaled array and fitted scaler.
    """
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def prepare_lead_scoring_data(
    records: List[Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare lead scoring dataset.
    Returns features DataFrame X and target Series y (1=converted, 0=not).
    """
    df = load_from_records(records)
    df = clean_dataframe(df)
    df = handle_missing_values(df)

    # Target: converted status
    if "status" in df.columns:
        df["target"] = (df["status"] == "converted").astype(int)
    elif "converted" in df.columns:
        df["target"] = df["converted"].astype(int)
    else:
        df["target"] = 0

    # Select available features
    available = [f for f in LEAD_FEATURES if f in df.columns]
    if not available:
        # Fallback: use all numeric columns
        available = df.select_dtypes(include=[np.number]).columns.tolist()
        available = [c for c in available if c != "target"]

    X = df[available].fillna(0)
    y = df["target"]
    return X, y


def prepare_churn_data(
    records: List[Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare customer churn dataset.
    Returns X features and y churn target (1=churned, 0=active).
    """
    df = load_from_records(records)
    df = clean_dataframe(df)
    df = engineer_customer_features(df)
    df = handle_missing_values(df)

    # Churn target: inactive > 90 days or explicit churn flag
    if "churned" in df.columns:
        df["target"] = df["churned"].astype(int)
    elif "days_since_last_purchase" in df.columns:
        df["target"] = (df["days_since_last_purchase"] > 90).astype(int)
    else:
        df["target"] = 0

    available = [f for f in CUSTOMER_FEATURES if f in df.columns]
    if not available:
        available = df.select_dtypes(include=[np.number]).columns.tolist()
        available = [c for c in available if c != "target"]

    X = df[available].fillna(0)
    y = df["target"]
    return X, y


def prepare_forecasting_data(
    records: List[Dict[str, Any]],
    date_col: str = "sale_date",
    value_col: str = "amount",
) -> pd.DataFrame:
    """
    Aggregate sales records into a daily time series for Prophet/ARIMA.
    Returns DataFrame with 'ds' (date) and 'y' (value) columns.
    """
    df = load_from_records(records)
    df = clean_dataframe(df)

    if date_col not in df.columns or value_col not in df.columns:
        logger.warning("Missing required columns: %s, %s", date_col, value_col)
        return pd.DataFrame(columns=["ds", "y"])

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", utc=True)
    df = df.dropna(subset=[date_col])
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce").fillna(0)

    # Aggregate to daily
    ts = df.groupby(df[date_col].dt.date)[value_col].sum().reset_index()
    ts.columns = ["ds", "y"]
    ts["ds"] = pd.to_datetime(ts["ds"])

    # Fill missing dates
    date_range = pd.date_range(ts["ds"].min(), ts["ds"].max(), freq="D")
    ts = ts.set_index("ds").reindex(date_range, fill_value=0).reset_index()
    ts.columns = ["ds", "y"]

    return ts


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standard train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() <= 10 else None)


def get_data_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a data quality profile report."""
    profile = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "numeric_stats": df.describe().to_dict() if not df.select_dtypes(include=np.number).empty else {},
        "duplicates": int(df.duplicated().sum()),
        "total_rows": len(df),
    }
    return profile
