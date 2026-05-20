from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .utils import safe_list


CXR_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]


@dataclass
class PatientContext:
    subject_id: int
    hadm_id: int
    target_time_offset: float
    label_row: dict[str, Any] | None
    labs: pd.DataFrame
    procedures: pd.DataFrame
    notes: pd.DataFrame
    cxr: pd.DataFrame
    ecg: pd.DataFrame
    echo: pd.DataFrame
    rx_history: pd.DataFrame


class PromptBuilder:
    def __init__(self, max_events_per_modality: int = 5) -> None:
        self.max_events = max_events_per_modality

    def build(self, context: PatientContext) -> tuple[str, float | None]:
        parts: list[str] = []
        max_input_time: float | None = None

        if context.label_row:
            row = context.label_row
            parts.append(
                "Patient and admission: "
                f"subject {context.subject_id}, admission {context.hadm_id}. "
                f"CVD coarse categories {row.get('CVD_coarse_category', 'unknown')}; "
                f"CVD fine categories {row.get('CVD_fine_category', 'unknown')}; "
                f"diagnosis titles {row.get('long_title', 'unknown')}; "
                f"ICD codes {row.get('norm_icd10_code', row.get('icd_code', 'unknown'))}."
            )
        else:
            parts.append(f"Patient and admission: subject {context.subject_id}, admission {context.hadm_id}.")

        lab_text, lab_time = self._summarize_labs(context.labs)
        if lab_text:
            parts.append(lab_text)
            max_input_time = self._max_time(max_input_time, lab_time)

        proc_text, proc_time = self._summarize_list_events(
            context.procedures, "Procedure summary", "itemid_list", "val_list"
        )
        if proc_text:
            parts.append(proc_text)
            max_input_time = self._max_time(max_input_time, proc_time)

        note_text, note_time = self._summarize_list_events(
            context.notes, "Clinical note summary", "note_type_list", "note_id_list"
        )
        if note_text:
            parts.append(note_text)
            max_input_time = self._max_time(max_input_time, note_time)

        cxr_text, cxr_time = self._summarize_cxr(context.cxr)
        if cxr_text:
            parts.append(cxr_text)
            max_input_time = self._max_time(max_input_time, cxr_time)

        ecg_text, ecg_time = self._summarize_ecg(context.ecg)
        if ecg_text:
            parts.append(ecg_text)
            max_input_time = self._max_time(max_input_time, ecg_time)

        echo_text, echo_time = self._summarize_echo(context.echo)
        if echo_text:
            parts.append(echo_text)
            max_input_time = self._max_time(max_input_time, echo_time)

        rx_text, rx_time = self._summarize_rx_history(context.rx_history)
        if rx_text:
            parts.append(rx_text)
            max_input_time = self._max_time(max_input_time, rx_time)

        if max_input_time is None:
            parts.append("No prior temporal multimodal events are available before this prescription time.")

        parts.append(
            "Task: recommend cardiovascular/cerebrovascular medications, core compounds, and dose choices "
            "using only evidence available before the target prescription time."
        )
        return "\n".join(parts), max_input_time

    def _prior(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        return df.sort_values("time_offset_hours").tail(self.max_events)

    def _summarize_labs(self, df: pd.DataFrame) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = []
        for _, row in df.iterrows():
            items = safe_list(row.get("itemid_list"))
            vals = safe_list(row.get("val_list"))
            pair_text = ", ".join(f"{item}={val}" for item, val in list(zip(items, vals))[:12])
            entries.append(f"t={row['time_offset_hours']:.2f}h labs [{pair_text}]")
        return "Laboratory trend before prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    def _summarize_list_events(
        self, df: pd.DataFrame, title: str, list_col: str, value_col: str
    ) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = []
        for _, row in df.iterrows():
            keys = safe_list(row.get(list_col))
            vals = safe_list(row.get(value_col))
            if vals:
                text = ", ".join(f"{k}:{v}" for k, v in list(zip(keys, vals))[:10])
            else:
                text = ", ".join(str(k) for k in keys[:10])
            entries.append(f"t={row['time_offset_hours']:.2f}h [{text}]")
        return f"{title} before prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    def _summarize_cxr(self, df: pd.DataFrame) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = []
        for _, row in df.iterrows():
            positives = [label for label in CXR_LABELS if pd.notna(row.get(label)) and float(row.get(label)) > 0]
            if not positives:
                positives = ["no structured positive label"]
            entries.append(f"t={row['time_offset_hours']:.2f}h CXR findings {', '.join(positives)}")
        return "Chest X-ray structured conclusions before prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    def _summarize_ecg(self, df: pd.DataFrame) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = []
        for _, row in df.iterrows():
            rr = safe_list(row.get("rr_list"))
            rr_text = ", ".join(str(x) for x in rr[:5]) if rr else "unknown"
            entries.append(f"t={row['time_offset_hours']:.2f}h ECG RR values [{rr_text}]")
        return "ECG structured measurements before prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    def _summarize_echo(self, df: pd.DataFrame) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = [f"t={row['time_offset_hours']:.2f}h echo study available" for _, row in df.iterrows()]
        return "Echocardiography evidence before prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    def _summarize_rx_history(self, df: pd.DataFrame) -> tuple[str | None, float | None]:
        df = self._prior(df)
        if df.empty:
            return None, None
        entries = []
        for _, row in df.iterrows():
            drugs = safe_list(row.get("drug_list"))
            doses = safe_list(row.get("dose_list"))
            text = ", ".join(f"{d}:{dose}" for d, dose in list(zip(drugs, doses))[:12])
            entries.append(f"t={row['time_offset_hours']:.2f}h prior medications [{text}]")
        return "Medication history before target prescription: " + "; ".join(entries) + ".", float(df["time_offset_hours"].max())

    @staticmethod
    def _max_time(current: float | None, candidate: float | None) -> float | None:
        if candidate is None:
            return current
        return candidate if current is None else max(current, candidate)
