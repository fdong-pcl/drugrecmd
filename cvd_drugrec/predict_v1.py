from __future__ import annotations

import argparse
import json
from pathlib import Path

from .recommend_service import RecommendService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1 CVD drug recommendation prediction.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/v1_model"))
    parser.add_argument("--country", choices=["CN", "US"], default="CN")
    parser.add_argument("--text", required=True)
    parser.add_argument("--known-diagnoses", nargs="*", default=[])
    parser.add_argument("--history-medications", nargs="*", default=[])
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    service = RecommendService(args.model_dir)
    result = service.recommend(
        patient_record=args.text,
        country=args.country,
        known_diagnoses=args.known_diagnoses,
        history_medications=args.history_medications,
        top_k=args.top_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
