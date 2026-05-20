from __future__ import annotations

import os

from fastapi import FastAPI

from cvd_drugrec.api.schemas import RecommendationRequest, RecommendationResponse
from cvd_drugrec.recommend_service import RecommendService


app = FastAPI(
    title="CVD Drug Recommendation Research API",
    version="0.1.0",
    description="Research prototype for CVD medication, compound, and dose recommendation.",
)

service = RecommendService(model_dir=os.getenv("CVD_DRUGREC_MODEL_DIR", "outputs/v1_model"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest) -> dict:
    return service.recommend(
        patient_record=request.patient_record,
        country=request.country,
        known_diagnoses=request.known_diagnoses,
        lab_summary=request.lab_summary,
        history_medications=request.history_medications,
        top_k=request.top_k,
    )
