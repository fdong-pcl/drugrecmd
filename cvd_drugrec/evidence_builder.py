from __future__ import annotations

from typing import Any

from .drug_knowledge import purpose_for_compound, risks_for_compound
from .utils import normalize_token


def disease_assessment(text: str, known_diagnoses: list[str] | None = None) -> list[dict[str, Any]]:
    normalized = normalize_token(text)
    diagnoses = list(known_diagnoses or [])
    rules = [
        ("冠心病 / acute coronary syndrome risk", ("冠心病", "胸痛", "胸闷", "troponin", "肌钙蛋白", "acs")),
        ("心力衰竭 / heart failure risk", ("心衰", "心力衰竭", "bnp", "心影增大", "水肿", "edema")),
        ("高血压 / hypertension", ("高血压", "hypertension", "血压")),
        ("房颤或血栓风险 / anticoagulation consideration", ("房颤", "atrial fibrillation", "血栓", "dvt", "pe")),
        ("肾功能受损 / renal impairment", ("egfr", "肌酐", "肾功能", "renal")),
    ]
    results = []
    for condition, keywords in rules:
        evidence = [keyword for keyword in keywords if normalize_token(keyword) in normalized]
        evidence.extend([diag for diag in diagnoses if normalize_token(diag) in normalize_token(condition)])
        if evidence:
            results.append({"condition": condition, "confidence": min(0.95, 0.45 + 0.12 * len(evidence)), "evidence": evidence})
    if not results and diagnoses:
        results.append({"condition": "user-provided diagnosis", "confidence": 0.5, "evidence": diagnoses})
    return results


def recommendation_evidence(
    compound: str,
    patient_text: str,
    model_score: float,
    history_medications: list[str] | None = None,
) -> list[str]:
    normalized = normalize_token(patient_text)
    evidence = []
    patient_signals = []
    for keyword in ["胸闷", "胸痛", "冠心病", "高血压", "心衰", "bnp", "肌钙蛋白", "egfr", "水肿", "房颤"]:
        if normalize_token(keyword) in normalized:
            patient_signals.append(keyword)
    if patient_signals:
        evidence.append("患者记录中出现与 CVD 治疗相关的证据: " + ", ".join(patient_signals[:6]))
    if history_medications:
        evidence.append("历史用药轨迹包含: " + ", ".join(history_medications[:8]))
    evidence.append(f"模型/规则层给出该核心化合物的推荐置信度 {model_score:.2f}")
    evidence.append("药理用途: " + purpose_for_compound(compound))
    return evidence


def safety_summary(text: str, compounds: list[str]) -> dict[str, Any]:
    normalized = normalize_token(text)
    missing = []
    if "肝" not in normalized and "alt" not in normalized and "ast" not in normalized:
        missing.append("肝功能")
    if "egfr" not in normalized and "肌酐" not in normalized and "肾功能" not in normalized:
        missing.append("肾功能")
    if "过敏" not in normalized:
        missing.append("过敏史")
    if "出血" not in normalized and any(c in {"aspirin", "heparin", "warfarin"} for c in compounds):
        missing.append("出血风险")
    risks = []
    for compound in compounds:
        risks.extend(risks_for_compound(compound))
    return {
        "ddi_risk": "not_computed_in_v1",
        "dose_risk": "needs_clinical_check",
        "missing_information": sorted(set(missing)),
        "compound_risks": sorted(set(risks)),
        "prototype_notice": "Research prototype only; recommendations require physician review.",
    }
