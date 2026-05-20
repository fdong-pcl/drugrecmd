# CVD Multimodal Temporal Drug Recommendation

This repository implements a research prototype for cardiovascular/cerebrovascular medication recommendation on MIMIC-derived multimodal temporal data.

The V1 system builds a time-leakage-safe gold dataset, trains a text baseline, evaluates drug/compound/dose recommendation, and exposes a FastAPI test endpoint that returns recommendations with evidence chains.

## Quick Start

```bash
cd drugrecmd
python build_gold_dataset.py --data-root ../TS_CVD_MM_Data --max-samples 2000 --output-dir CVD_DrugRec_Data
python train_v1.py --data-dir CVD_DrugRec_Data --output-dir outputs/v1_model
python evaluate_v1.py --data CVD_DrugRec_Data/gold_test.jsonl --model-dir outputs/v1_model
python predict_v1.py --model-dir outputs/v1_model --country CN --text "65岁男性，既往高血压、冠心病，本次胸闷入院，肌钙蛋白升高，BNP升高，eGFR 55。"
uvicorn api.app:app --reload --port 8000
```

Example API:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"country":"CN","patient_record":"65岁男性，既往高血压、冠心病，本次胸闷入院，肌钙蛋白升高，BNP升高，eGFR 55，胸片提示心影增大。既往使用阿司匹林和阿托伐他汀。","known_diagnoses":["冠心病","高血压","疑似心力衰竭"]}'
```

## Safety

This is a research prototype only. It is not a clinical decision system and all outputs require physician review.
