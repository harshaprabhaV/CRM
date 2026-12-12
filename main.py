
"""ClientIQ FastAPI backend: serves exported CRM outputs and analytics."""

from pathlib import Path
import json
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent


def find_package_dir() -> Path:
    candidates = [
        BASE_DIR / "ClientIQ_Final_Backend_Deployment",
        BASE_DIR / "ClientIQ",
        BASE_DIR / "ClientIQ_Final_Backend_Deployment" / "ClientIQ",
        BASE_DIR,
    ]

    for candidate in candidates:
        if (candidate / "outputs").is_dir() and (candidate / "reports").is_dir():
            return candidate

    raise RuntimeError(
        "ClientIQ package not found. Extract the deployment folder beside main.py."
    )


PACKAGE_DIR = find_package_dir()
OUTPUT_DIR = PACKAGE_DIR / "outputs"
REPORT_DIR = PACKAGE_DIR / "reports"

app = FastAPI(
    title="ClientIQ API",
    description="Customer Intelligence Platform API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_csv(filename: str) -> pd.DataFrame:
    path = OUTPUT_DIR / filename

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Export not found: {filename}")

    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


def read_json(filename: str) -> dict:
    path = REPORT_DIR / filename

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report not found: {filename}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/")
def root():
    return {
        "project": "ClientIQ",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    required = [
        "clientiq_unified_customer_intelligence.csv",
        "clientiq_customer_churn_predictions.csv",
        "clientiq_next_month_sales_forecast.csv",
    ]

    available = {
        name: (OUTPUT_DIR / name).exists()
        for name in required
    }

    return {
        "status": "healthy" if all(available.values()) else "degraded",
        "package_dir": str(PACKAGE_DIR),
        "exports": available,
        "model_inference": (
            "Not enabled: trained .pth checkpoints are not included."
        )
    }


@app.get("/api/dashboard/kpis")
def dashboard_kpis():
    return read_json("clientiq_dashboard_kpis.json")


@app.get("/api/customers")
def customers(
    search: Optional[str] = Query(default=None),
    risk_band: Optional[str] = Query(default=None),
    priority: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    df = read_csv("clientiq_unified_customer_intelligence.csv")

    if search:
        search = search.strip().lower()
        df = df[
            df["customer_id"].astype(str).str.lower().str.contains(
                search, na=False
            )
        ]

    if risk_band:
        df = df[
            df["risk_band"].astype(str).str.lower() == risk_band.lower()
        ]

    if priority:
        df = df[
            df["crm_priority"].astype(str).str.lower() == priority.lower()
        ]

    total = len(df)
    df = df.iloc[offset:offset + limit].copy()
    df = df.astype(object).where(pd.notna(df), None)

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "customers": df.to_dict(orient="records")
    }


@app.get("/api/customers/{customer_id}")
def customer_detail(customer_id: str):
    df = read_csv("clientiq_unified_customer_intelligence.csv")

    match = df[df["customer_id"].astype(str) == customer_id]

    if match.empty:
        raise HTTPException(status_code=404, detail="Customer not found")

    row = match.iloc[0].astype(object).where(pd.notna(match.iloc[0]), None)
    return row.to_dict()


@app.get("/api/churn/summary")
def churn_summary():
    df = read_csv("clientiq_customer_churn_predictions.csv")

    return {
        "customers_scored": int(len(df)),
        "predicted_churn": int(df["predicted_churn"].sum()),
        "risk_distribution": df["risk_band"].value_counts(
            dropna=False
        ).to_dict(),
        "threshold": (
            float(df["decision_threshold"].iloc[0]) if len(df) else None
        )
    }


@app.get("/api/sales/forecast")
def sales_forecast():
    df = read_csv("clientiq_next_month_sales_forecast.csv")
    df = df.astype(object).where(pd.notna(df), None)
    return df.to_dict(orient="records")


@app.get("/api/recommendations/sample")
def recommendations_sample():
    return read_csv(
        "clientiq_recommendation_inference_sample.csv"
    ).head(100).to_dict(orient="records")


@app.get("/api/sentiment/summary")
def sentiment_summary():
    return read_json("clientiq_sentiment_inference_summary.json")


@app.get("/api/modules/status")
def module_status():
    metadata = read_json("clientiq_unified_integration_metadata.json")

    return {
        "customer_segmentation": "Available in unified CRM export",
        "churn_prediction": "Exported predictions available; live inference pending",
        "customer_lifetime_value": "Experimental; not used for CRM priority",
        "lead_conversion": metadata.get(
            "lead_conversion_model_status", "Unknown"
        ),
        "customer_journey": "Aggregated journey KPIs/report only",
        "sales_forecasting": "Experimental exported forecast",
        "sentiment_analysis": "Exported sentiment results available",
        "product_recommendations": "Exported recommendation results available"
    }
