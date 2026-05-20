from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .drug_knowledge import compound_for_drug, country_drug_name
from .utils import normalize_token


class DrugStandardizer:
    """Small standardization layer for V1.

    V1 uses a local mapping CSV when present and falls back to heuristic
    ingredient normalization. This keeps the system runnable while leaving a
    clear seam for RxNorm/ATC/DrugBank enrichment.
    """

    def __init__(self, mapping_path: str | Path | None = None) -> None:
        self.mapping: dict[str, dict[str, str]] = {}
        if mapping_path and Path(mapping_path).exists():
            self.load_mapping(Path(mapping_path))

    def load_mapping(self, path: Path) -> None:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                drug = normalize_token(row.get("drug_name", ""))
                if not drug:
                    continue
                self.mapping[drug] = {
                    "compound": row.get("compound", "") or compound_for_drug(drug),
                    "rxnorm": row.get("rxnorm", ""),
                    "atc": row.get("atc", ""),
                    "drugbank": row.get("drugbank", ""),
                    "cn_name": row.get("cn_name", ""),
                    "us_name": row.get("us_name", ""),
                }

    def standardize(self, drug_name: str) -> dict[str, Any]:
        normalized = normalize_token(drug_name)
        mapped = dict(self.mapping.get(normalized, {}))
        compound = mapped.get("compound") or compound_for_drug(normalized)
        mapped.update(
            {
                "drug_name": str(drug_name),
                "normalized_drug": normalized,
                "compound": compound,
                "rxnorm": mapped.get("rxnorm", ""),
                "atc": mapped.get("atc", ""),
                "drugbank": mapped.get("drugbank", ""),
            }
        )
        return mapped

    def country_name(self, drug_name_or_compound: str, country: str) -> str:
        normalized = normalize_token(drug_name_or_compound)
        mapped = self.mapping.get(normalized)
        if mapped:
            key = "cn_name" if country.upper() == "CN" else "us_name"
            if mapped.get(key):
                return mapped[key]
        compound = mapped.get("compound") if mapped else compound_for_drug(normalized)
        return country_drug_name(compound, country)
