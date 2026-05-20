from __future__ import annotations

from pathlib import Path
from typing import Any

from .drug_knowledge import country_drug_name, keyword_candidates, purpose_for_compound
from .evidence_builder import disease_assessment, recommendation_evidence, safety_summary
from .models.v1_baseline import V1TextBaseline


class RecommendService:
    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model: V1TextBaseline | None = None
        if model_dir:
            model_path = Path(model_dir) / "v1_text_baseline.joblib"
            if model_path.exists():
                self.model = V1TextBaseline.load(Path(model_dir))

    def recommend(
        self,
        patient_record: str,
        country: str = "CN",
        known_diagnoses: list[str] | None = None,
        lab_summary: dict[str, Any] | None = None,
        history_medications: list[str] | None = None,
        top_k: int = 6,
    ) -> dict[str, Any]:
        text = self._compose_text(patient_record, known_diagnoses, lab_summary, history_medications)
        if self.model:
            prediction = self.model.predict(text, top_k=top_k)
            compounds = prediction.compounds
            dose_buckets = prediction.dose_buckets
        else:
            compounds = [(compound, 0.55) for compound in keyword_candidates(text, limit=top_k)]
            dose_buckets = [("medium", 0.3)]
        if not compounds:
            compounds = [("atorvastatin", 0.25), ("aspirin", 0.25)]

        recommendations = []
        for compound, score in compounds[:top_k]:
            dose_bucket = dose_buckets[0][0] if dose_buckets else "unknown"
            recommendations.append(
                {
                    "compound": compound,
                    "drug_name": country_drug_name(compound, country),
                    "country_specific_name": country_drug_name(compound, country),
                    "dose": self._dose_phrase(compound, dose_bucket),
                    "dose_bucket": dose_bucket,
                    "confidence": round(float(score), 4),
                    "purpose": purpose_for_compound(compound),
                    "evidence_chain": recommendation_evidence(compound, text, float(score), history_medications),
                    "warnings": ["V1 dose is a research estimate and must be checked by a clinician."],
                }
            )

        compound_names = [item["compound"] for item in recommendations]
        return {
            "country": country.upper(),
            "disease_assessment": disease_assessment(text, known_diagnoses),
            "recommendations": recommendations,
            "safety_summary": safety_summary(text, compound_names),
        }

    def _compose_text(
        self,
        patient_record: str,
        known_diagnoses: list[str] | None,
        lab_summary: dict[str, Any] | None,
        history_medications: list[str] | None,
    ) -> str:
        parts = [patient_record]
        if known_diagnoses:
            parts.append("Known diagnoses: " + ", ".join(known_diagnoses))
        if lab_summary:
            parts.append("Lab summary: " + ", ".join(f"{k}={v}" for k, v in lab_summary.items()))
        if history_medications:
            parts.append("History medications: " + ", ".join(history_medications))
        return "\n".join(parts)

    @staticmethod
    def _dose_phrase(compound: str, dose_bucket: str) -> str:
        defaults = {
            "aspirin": {"low": "81 mg daily", "medium": "100 mg daily", "high": "325 mg daily"},
            "atorvastatin": {"low": "10 mg daily", "medium": "20 mg daily", "high": "40 mg daily"},
            "heparin": {"very_high": "5000 units per protocol", "high": "5000 units per protocol"},
            "furosemide": {"medium": "20 mg per clinical status", "high": "40 mg per clinical status"},
            "metoprolol": {"low": "12.5 mg per clinical status", "medium": "25 mg per clinical status"},
            "lisinopril": {"low": "2.5 mg daily", "medium": "5 mg daily"},
            "warfarin": {"low": "2 mg daily with INR monitoring", "medium": "5 mg daily with INR monitoring"},
        }
        return defaults.get(compound, {}).get(dose_bucket, f"{dose_bucket} dose bucket; verify with local protocol")
