from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    country: Literal["CN", "US"] = "CN"
    patient_record: str = Field(..., min_length=1)
    known_diagnoses: list[str] = Field(default_factory=list)
    lab_summary: dict[str, Any] = Field(default_factory=dict)
    history_medications: list[str] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=20)


class RecommendationResponse(BaseModel):
    country: str
    disease_assessment: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    safety_summary: dict[str, Any]
