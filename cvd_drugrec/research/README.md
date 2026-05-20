# Research Design

## Model

The planned model is `Time-aware CVD-MMFLAME-Dose`.

Inputs are medication-timepoint samples built from events that occur strictly before the target prescription. The encoder consumes:

- CVD labels and ICD descriptions
- laboratory trends
- procedure events
- clinical note identifiers or summaries
- CXR/ECG/Echo structured conclusions or reports
- prior medications and doses

Outputs are:

- core compounds
- local drug names
- dose buckets and numeric dose candidates

## Stages

1. V1 text baseline and API.
2. Time-aware multimodal encoder.
3. Compound-drug-dose multitask heads.
4. FLAME-style list refinement with `add_compound`, `add_drug`, `remove_drug`, `replace_drug`, and `adjust_dose`.
5. Safety reward and country-specific drug mapping.

## Evaluation

- Drug: Jaccard, Precision, Recall, F1.
- Compound: Precision, Recall, F1.
- Dose: bucket accuracy and numeric error when available.
- Safety: DDI rate, duplicate compound rate, dose warning rate.
- Evidence: every recommendation must include patient evidence, model/data evidence, pharmacological purpose, and missing-information warnings.
