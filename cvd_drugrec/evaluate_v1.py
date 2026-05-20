from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import dose_accuracy, mean_metrics, set_metrics
from .models.v1_baseline import V1TextBaseline
from .utils import read_jsonl


def evaluate(data_path: Path, model_dir: Path, top_k: int = 8) -> dict:
    rows = read_jsonl(data_path)
    model = V1TextBaseline.load(model_dir)
    drug_metrics = []
    compound_metrics = []
    dose_scores = []
    examples = []
    for row in rows:
        pred = model.predict(row["input_text"], top_k=top_k)
        pred_drugs = [label for label, _ in pred.drugs]
        pred_compounds = [label for label, _ in pred.compounds]
        pred_doses = [label for label, _ in pred.dose_buckets]
        drug_metrics.append(set_metrics(pred_drugs, row.get("target_drugs", [])))
        compound_metrics.append(set_metrics(pred_compounds, row.get("target_compounds", [])))
        dose_scores.append(dose_accuracy(pred_doses, row.get("target_dose_buckets", [])))
        if len(examples) < 5:
            examples.append(
                {
                    "sample_id": row.get("sample_id"),
                    "pred_drugs": pred_drugs,
                    "true_drugs": row.get("target_drugs", []),
                    "pred_compounds": pred_compounds,
                    "true_compounds": row.get("target_compounds", []),
                    "pred_dose_buckets": pred_doses,
                    "true_dose_buckets": row.get("target_dose_buckets", []),
                }
            )
    return {
        "data_path": str(data_path),
        "rows": len(rows),
        "top_k": top_k,
        "drug": mean_metrics(drug_metrics),
        "compound": mean_metrics(compound_metrics),
        "dose_bucket_accuracy": sum(dose_scores) / len(dose_scores) if dose_scores else 0.0,
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V1 CVD drug recommendation baseline.")
    parser.add_argument("--data", type=Path, default=Path("CVD_DrugRec_Data/gold_test.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/v1_model"))
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate(args.data, args.model_dir, args.top_k)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
