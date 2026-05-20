from __future__ import annotations

import argparse
import json
from pathlib import Path

from .models.v1_baseline import train_from_jsonl
from .utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V1 text baseline for CVD drug recommendation.")
    parser.add_argument("--data-dir", type=Path, default=Path("CVD_DrugRec_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/v1_model"))
    parser.add_argument("--max-train-rows", type=int, default=None)
    args = parser.parse_args()

    train_path = args.data_dir / "gold_train.jsonl"
    model = train_from_jsonl(train_path, args.output_dir, args.max_train_rows)
    rows = read_jsonl(train_path)
    if args.max_train_rows:
        rows = rows[: args.max_train_rows]
    report = {
        "train_path": str(train_path),
        "output_dir": str(args.output_dir),
        "train_rows": len(rows),
        "drug_labels": len(getattr(model.drug_mlb, "classes_", [])),
        "compound_labels": len(getattr(model.compound_mlb, "classes_", [])),
        "dose_labels": len(getattr(model.dose_mlb, "classes_", [])),
        "model": "TF-IDF + OneVsRest LogisticRegression baseline",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "train_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
