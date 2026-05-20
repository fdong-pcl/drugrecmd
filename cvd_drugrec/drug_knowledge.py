from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .utils import normalize_token


@dataclass(frozen=True)
class DrugKnowledge:
    compound: str
    drug_class: str
    purpose: str
    risks: tuple[str, ...]
    cn_name: str
    us_name: str
    keywords: tuple[str, ...]


KNOWLEDGE: dict[str, DrugKnowledge] = {
    "aspirin": DrugKnowledge(
        compound="aspirin",
        drug_class="antiplatelet",
        purpose="抗血小板，降低冠心病和缺血性脑血管事件的血栓风险",
        risks=("出血风险", "胃肠道不良反应", "阿司匹林过敏"),
        cn_name="阿司匹林肠溶片",
        us_name="aspirin",
        keywords=("aspirin", "阿司匹林", "冠心病", "胸痛", "胸闷", "acs", "stroke", "卒中"),
    ),
    "atorvastatin": DrugKnowledge(
        compound="atorvastatin",
        drug_class="statin",
        purpose="调脂、稳定动脉粥样硬化斑块，降低心血管事件风险",
        risks=("肝功能异常", "肌痛/横纹肌溶解风险"),
        cn_name="阿托伐他汀钙片",
        us_name="atorvastatin",
        keywords=("atorvastatin", "阿托伐他汀", "statin", "冠心病", "高脂血症", "动脉粥样硬化"),
    ),
    "heparin": DrugKnowledge(
        compound="heparin",
        drug_class="anticoagulant",
        purpose="抗凝，预防或治疗血栓形成",
        risks=("出血风险", "血小板减少", "肾功能/凝血功能需评估"),
        cn_name="肝素钠注射液",
        us_name="heparin",
        keywords=("heparin", "肝素", "血栓", "dvt", "pe", "acs", "抗凝"),
    ),
    "furosemide": DrugKnowledge(
        compound="furosemide",
        drug_class="loop diuretic",
        purpose="利尿、减轻容量负荷，常用于心力衰竭或水肿",
        risks=("电解质紊乱", "肾功能恶化", "低血压"),
        cn_name="呋塞米片/注射液",
        us_name="furosemide",
        keywords=("furosemide", "呋塞米", "bnp", "心衰", "心力衰竭", "水肿", "肺水肿"),
    ),
    "metoprolol": DrugKnowledge(
        compound="metoprolol",
        drug_class="beta blocker",
        purpose="控制心率和血压，降低部分冠心病/心衰患者心血管风险",
        risks=("心动过缓", "低血压", "传导阻滞"),
        cn_name="美托洛尔片",
        us_name="metoprolol",
        keywords=("metoprolol", "美托洛尔", "心率", "高血压", "冠心病", "心衰"),
    ),
    "lisinopril": DrugKnowledge(
        compound="lisinopril",
        drug_class="ACE inhibitor",
        purpose="降压、改善心衰或肾脏保护相关治疗目标",
        risks=("高钾血症", "肾功能恶化", "干咳/血管性水肿"),
        cn_name="赖诺普利片",
        us_name="lisinopril",
        keywords=("lisinopril", "赖诺普利", "ace", "高血压", "心衰", "蛋白尿"),
    ),
    "warfarin": DrugKnowledge(
        compound="warfarin",
        drug_class="oral anticoagulant",
        purpose="长期抗凝，常用于房颤、瓣膜病或血栓风险管理",
        risks=("出血风险", "INR 监测", "药物和食物相互作用"),
        cn_name="华法林钠片",
        us_name="warfarin",
        keywords=("warfarin", "华法林", "房颤", "atrial fibrillation", "瓣膜", "抗凝"),
    ),
}


ALIASES = {
    "acetylsalicylic acid": "aspirin",
    "asa": "aspirin",
    "lipitor": "atorvastatin",
    "lasix": "furosemide",
    "lopressor": "metoprolol",
    "toprol": "metoprolol",
    "coumadin": "warfarin",
}


def compound_for_drug(drug_name: str) -> str:
    normalized = normalize_token(drug_name)
    if normalized in ALIASES:
        return ALIASES[normalized]
    for compound in KNOWLEDGE:
        if compound in normalized:
            return compound
    return normalized


def country_drug_name(compound: str, country: str) -> str:
    knowledge = KNOWLEDGE.get(compound)
    if not knowledge:
        return compound
    return knowledge.cn_name if country.upper() == "CN" else knowledge.us_name


def purpose_for_compound(compound: str) -> str:
    return KNOWLEDGE.get(compound, DrugKnowledge(compound, "unknown", "训练数据中学习到的候选用药", (), compound, compound, ())).purpose


def risks_for_compound(compound: str) -> list[str]:
    knowledge = KNOWLEDGE.get(compound)
    return list(knowledge.risks) if knowledge else ["需结合过敏史、肝肾功能、相互作用和真实医嘱确认"]


def keyword_candidates(text: str, limit: int = 8) -> list[str]:
    normalized = normalize_token(text)
    scored: list[tuple[int, str]] = []
    for compound, knowledge in KNOWLEDGE.items():
        score = sum(1 for keyword in knowledge.keywords if normalize_token(keyword) in normalized)
        if score:
            scored.append((score, compound))
    scored.sort(reverse=True)
    return [compound for _, compound in scored[:limit]]


def merge_unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            merged.append(value)
    return merged
