from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .drug_standardizer import DrugStandardizer
from .prompt_builder import PatientContext, PromptBuilder
from .utils import dose_bucket, read_subject_split, safe_list, write_jsonl


DEFAULT_DATA_ROOT = Path("TS_CVD_MM_Data")


def _to_int(value: Any) -> int | None:
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _load_splits(data_root: Path) -> dict[str, set[int]]:
    split_dir = data_root / "step4_labels_splits" / "splits"
    return {
        "train": read_subject_split(split_dir / "train_subjects_all.txt"),
        "val": read_subject_split(split_dir / "val_subjects_all.txt"),
        "test": read_subject_split(split_dir / "test_subjects_all.txt"),
    }


def _subject_split(subject_id: int, splits: dict[str, set[int]]) -> str | None:
    for split, subjects in splits.items():
        if subject_id in subjects:
            return split
    return None


def _load_labels(data_root: Path) -> dict[tuple[int, int], dict[str, Any]]:
    path = data_root / "step4_labels_splits" / "labels" / "cohort_labels_all.csv"
    usecols = [
        "subject_id",
        "hadm_id",
        "admittime",
        "dischtime",
        "CVD_coarse_category",
        "CVD_fine_category",
        "icd_code",
        "norm_icd10_code",
        "long_title",
        "mortality_in_hospital",
        "mortality_30d",
        "readmission_30d_hosp",
        "readmission_30d_icu",
    ]
    df = pd.read_csv(path, usecols=usecols)
    labels: dict[tuple[int, int], dict[str, Any]] = {}
    for _, row in df.iterrows():
        subject_id = _to_int(row["subject_id"])
        hadm_id = _to_int(row["hadm_id"])
        if subject_id is None or hadm_id is None:
            continue
        labels[(subject_id, hadm_id)] = row.to_dict()
    return labels


def _read_csv_filtered(path: Path, hadm_ids: set[int], usecols: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=usecols)
    chunks = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000):
        chunk["hadm_id"] = chunk["hadm_id"].map(_to_int)
        chunk["subject_id"] = chunk["subject_id"].map(_to_int)
        chunk = chunk[chunk["hadm_id"].isin(hadm_ids)]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    return pd.concat(chunks, ignore_index=True)


def _group_by_hadm(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    if df.empty:
        return {}
    return {int(hadm_id): group.copy() for hadm_id, group in df.groupby("hadm_id", sort=False)}


def _load_targets(data_root: Path, splits: dict[str, set[int]], max_samples: int | None) -> pd.DataFrame:
    path = data_root / "step3_temporal_timeline" / "details_rx_grp_all.csv.gz"
    usecols = ["subject_id", "hadm_id", "starttime", "time_offset_hours", "drug_list", "dose_list", "reference_id"]
    chunks = []
    remaining = max_samples
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200_000):
        chunk["subject_id"] = chunk["subject_id"].map(_to_int)
        chunk["hadm_id"] = chunk["hadm_id"].map(_to_int)
        chunk = chunk.dropna(subset=["subject_id", "hadm_id", "time_offset_hours"])
        chunk["split"] = chunk["subject_id"].map(lambda x: _subject_split(int(x), splits))
        chunk = chunk[chunk["split"].notna()]
        if chunk.empty:
            continue
        if remaining is not None:
            take = min(remaining, len(chunk))
            chunks.append(chunk.head(take))
            remaining -= take
            if remaining <= 0:
                break
        else:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=usecols + ["split"])
    targets = pd.concat(chunks, ignore_index=True)
    targets["sample_id"] = [f"{row.split}_{int(row.subject_id)}_{int(row.hadm_id)}_{row.reference_id}" for row in targets.itertuples()]
    return targets


def _prior_events(grouped: dict[int, pd.DataFrame], hadm_id: int, target_time: float) -> pd.DataFrame:
    df = grouped.get(hadm_id)
    if df is None or df.empty:
        return pd.DataFrame()
    return df[df["time_offset_hours"] < target_time].copy()


def build_gold_dataset(
    data_root: Path,
    output_dir: Path,
    max_samples: int | None = None,
    mapping_path: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = _load_splits(data_root)
    labels = _load_labels(data_root)
    targets = _load_targets(data_root, splits, max_samples)
    hadm_ids = {int(x) for x in targets["hadm_id"].dropna().unique()}

    timeline_dir = data_root / "step3_temporal_timeline"
    rx_all = _read_csv_filtered(
        timeline_dir / "details_rx_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "starttime", "time_offset_hours", "drug_list", "dose_list", "reference_id"],
    )
    labs = _read_csv_filtered(
        timeline_dir / "details_lab_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "charttime", "time_offset_hours", "itemid_list", "val_list", "reference_id"],
    )
    proc = _read_csv_filtered(
        timeline_dir / "details_proc_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "starttime", "time_offset_hours", "itemid_list", "val_list", "reference_id"],
    )
    notes = _read_csv_filtered(
        timeline_dir / "details_notes_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "charttime", "time_offset_hours", "note_id_list", "note_type_list", "reference_id"],
    )
    cxr = _read_csv_filtered(
        timeline_dir / "details_cxr_grp_all.csv.gz",
        hadm_ids,
        [
            "subject_id",
            "hadm_id",
            "cxr_time",
            "time_offset_hours",
            "study_id_list",
            "view_pos_list",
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
            "reference_id",
        ],
    )
    ecg = _read_csv_filtered(
        timeline_dir / "details_ecg_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "ecg_time", "time_offset_hours", "study_id_list", "rr_list", "reference_id"],
    )
    echo = _read_csv_filtered(
        timeline_dir / "details_echo_grp_all.csv.gz",
        hadm_ids,
        ["subject_id", "hadm_id", "echo_time", "time_offset_hours", "study_id_list", "reference_id"],
    )

    grouped = {
        "rx": _group_by_hadm(rx_all),
        "labs": _group_by_hadm(labs),
        "proc": _group_by_hadm(proc),
        "notes": _group_by_hadm(notes),
        "cxr": _group_by_hadm(cxr),
        "ecg": _group_by_hadm(ecg),
        "echo": _group_by_hadm(echo),
    }

    standardizer = DrugStandardizer(mapping_path)
    prompt_builder = PromptBuilder()
    rows_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    drug_counter: Counter[str] = Counter()
    compound_counter: Counter[str] = Counter()
    dose_counter: Counter[str] = Counter()
    leakage_violations = 0
    skipped_empty_targets = 0

    for row in targets.itertuples(index=False):
        subject_id = int(row.subject_id)
        hadm_id = int(row.hadm_id)
        target_time = float(row.time_offset_hours)
        target_drugs = [str(x) for x in safe_list(row.drug_list)]
        target_doses = [str(x) for x in safe_list(row.dose_list)]
        if not target_drugs:
            skipped_empty_targets += 1
            continue
        if len(target_doses) < len(target_drugs):
            target_doses = target_doses + ["unknown"] * (len(target_drugs) - len(target_doses))
        target_doses = target_doses[: len(target_drugs)]

        standardized = [standardizer.standardize(drug) for drug in target_drugs]
        target_compounds = [item["compound"] for item in standardized]
        dose_buckets = [dose_bucket(dose) for dose in target_doses]
        for drug in target_drugs:
            drug_counter[drug] += 1
        for compound in target_compounds:
            compound_counter[compound] += 1
        for bucket in dose_buckets:
            dose_counter[bucket] += 1

        context = PatientContext(
            subject_id=subject_id,
            hadm_id=hadm_id,
            target_time_offset=target_time,
            label_row=labels.get((subject_id, hadm_id)),
            labs=_prior_events(grouped["labs"], hadm_id, target_time),
            procedures=_prior_events(grouped["proc"], hadm_id, target_time),
            notes=_prior_events(grouped["notes"], hadm_id, target_time),
            cxr=_prior_events(grouped["cxr"], hadm_id, target_time),
            ecg=_prior_events(grouped["ecg"], hadm_id, target_time),
            echo=_prior_events(grouped["echo"], hadm_id, target_time),
            rx_history=_prior_events(grouped["rx"], hadm_id, target_time),
        )
        input_text, evidence_time_max = prompt_builder.build(context)
        if evidence_time_max is not None and evidence_time_max >= target_time:
            leakage_violations += 1
            continue

        sample = {
            "sample_id": row.sample_id,
            "subject_id": subject_id,
            "hadm_id": hadm_id,
            "split": row.split,
            "target_time": row.starttime,
            "target_time_offset_hours": target_time,
            "evidence_time_max": evidence_time_max,
            "input_text": input_text,
            "target_drugs": target_drugs,
            "target_doses": target_doses,
            "target_dose_buckets": dose_buckets,
            "target_compounds": target_compounds,
            "target_standard_codes": standardized,
        }
        rows_by_split[str(row.split)].append(sample)

    counts = {}
    for split in ["train", "val", "test"]:
        counts[split] = write_jsonl(output_dir / f"gold_{split}.jsonl", rows_by_split.get(split, []))

    _write_vocab(output_dir / "drug_vocab.json", drug_counter)
    _write_vocab(output_dir / "compound_vocab.json", compound_counter)
    _write_vocab(output_dir / "dose_vocab.json", dose_counter)
    _write_mapping(output_dir / "mapping_drug_compound.csv", drug_counter, standardizer)

    report = {
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "max_samples": max_samples,
        "split_counts": counts,
        "targets_loaded": int(len(targets)),
        "unique_hadm_loaded": int(len(hadm_ids)),
        "skipped_empty_targets": skipped_empty_targets,
        "leakage_violations": leakage_violations,
        "top_drugs": drug_counter.most_common(20),
        "top_compounds": compound_counter.most_common(20),
        "dose_buckets": dose_counter.most_common(),
        "causal_rule": "All input events must satisfy time_offset_hours < target_time_offset_hours.",
    }
    with (output_dir / "data_build_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return report


def _write_vocab(path: Path, counter: Counter[str]) -> None:
    items = [{"label": label, "count": count, "index": idx} for idx, (label, count) in enumerate(counter.most_common())]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(items, handle, ensure_ascii=False, indent=2)


def _write_mapping(path: Path, drug_counter: Counter[str], standardizer: DrugStandardizer) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("drug_name,compound,rxnorm,atc,drugbank,cn_name,us_name,count\n")
        for drug, count in drug_counter.most_common():
            item = standardizer.standardize(drug)
            handle.write(
                ",".join(
                    [
                        _csv(item.get("drug_name", "")),
                        _csv(item.get("compound", "")),
                        _csv(item.get("rxnorm", "")),
                        _csv(item.get("atc", "")),
                        _csv(item.get("drugbank", "")),
                        _csv(standardizer.country_name(item.get("compound", ""), "CN")),
                        _csv(standardizer.country_name(item.get("compound", ""), "US")),
                        str(count),
                    ]
                )
                + "\n"
            )


def _csv(value: Any) -> str:
    text = str(value).replace('"', '""')
    return f'"{text}"'


def main() -> None:
    parser = argparse.ArgumentParser(description="Build time-leakage-safe CVD drug recommendation gold data.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("CVD_DrugRec_Data"))
    parser.add_argument("--max-samples", type=int, default=None, help="Optional fast smoke-test sample limit.")
    parser.add_argument("--mapping-path", type=Path, default=None, help="Optional drug mapping CSV.")
    args = parser.parse_args()
    report = build_gold_dataset(args.data_root, args.output_dir, args.max_samples, args.mapping_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
