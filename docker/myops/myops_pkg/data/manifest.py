from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from myops.data.labels import (
    STAGE_COARSE,
    STAGE_FINE,
    TRACK_CINE,
    TRACK_MYOPS,
    center_domain_id,
    modality_presence_mask,
    supervision_mask,
)
from myops.utils.io import load_nifti, write_jsonl


def _extract_case_shape_spacing(image_path: Path) -> tuple[list[int], list[float]]:
    data, _, spacing, _ = load_nifti(image_path)
    return list(data.shape), [float(v) for v in spacing]


def build_myops_manifest(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    manifest: list[dict[str, Any]] = []
    track_root = root / "MyoPS_train"
    for center_dir in sorted(track_root.iterdir()):
        if not center_dir.is_dir():
            continue
        for case_dir in sorted(center_dir.iterdir()):
            if not case_dir.is_dir():
                continue
            case_id = case_dir.name
            image_paths: dict[str, str] = {}
            available_modalities: list[str] = []
            for modality in ["LGE", "C0", "T2"]:
                modality_path = case_dir / f"{case_id}_{modality}.nii.gz"
                if modality_path.exists():
                    image_paths[modality] = str(modality_path)
                    available_modalities.append(modality)
            label_path = case_dir / f"{case_id}_gd.nii.gz"
            label_array, _, _, _ = load_nifti(label_path)
            shape, spacing = _extract_case_shape_spacing(label_path)
            labels_present = sorted(int(v) for v in np.unique(label_array) if int(v) != 0)
            manifest.append({
                "track": TRACK_MYOPS,
                "center": center_dir.name,
                "case_id": case_id,
                "image_paths": image_paths,
                "label_path": str(label_path),
                "available_modalities": available_modalities,
                "modality_presence_mask": modality_presence_mask(TRACK_MYOPS, available_modalities),
                "coarse_supervision_mask": supervision_mask(TRACK_MYOPS, center_dir.name, STAGE_COARSE),
                "fine_supervision_mask": supervision_mask(TRACK_MYOPS, center_dir.name, STAGE_FINE),
                "center_domain_id": center_domain_id(TRACK_MYOPS, center_dir.name),
                "labels_present": labels_present,
                "has_scar": bool(2221 in labels_present),
                "has_edema": bool(1220 in labels_present),
                "shape": shape,
                "spacing": spacing,
            })
    return manifest


def build_cine_manifest(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    manifest: list[dict[str, Any]] = []
    track_root = root / "CineMyoPS_train"
    for center_dir in sorted(track_root.iterdir()):
        if not center_dir.is_dir():
            continue
        for cine_path in sorted(center_dir.glob("*_Cine.nii.gz")):
            case_id = cine_path.name.replace("_Cine.nii.gz", "")
            label_path = center_dir / f"{case_id}_gd.nii.gz"
            shape, spacing = _extract_case_shape_spacing(cine_path)
            if label_path.exists():
                label_array, _, _, _ = load_nifti(label_path)
                labels_present = sorted(int(v) for v in np.unique(label_array) if int(v) != 0)
                coarse_supervision = supervision_mask(TRACK_CINE, center_dir.name, STAGE_COARSE)
                fine_supervision = supervision_mask(TRACK_CINE, center_dir.name, STAGE_FINE)
                label_path_value: str | None = str(label_path)
            else:
                labels_present = []
                coarse_supervision = supervision_mask(TRACK_CINE, "inference", STAGE_COARSE)
                fine_supervision = supervision_mask(TRACK_CINE, "inference", STAGE_FINE)
                label_path_value = None
            manifest.append({
                "track": TRACK_CINE,
                "center": center_dir.name,
                "case_id": case_id,
                "image_paths": {"Cine": str(cine_path)},
                "label_path": label_path_value,
                "available_modalities": ["Cine"],
                "modality_presence_mask": modality_presence_mask(TRACK_CINE, ["Cine"]),
                "coarse_supervision_mask": coarse_supervision,
                "fine_supervision_mask": fine_supervision,
                "center_domain_id": center_domain_id(TRACK_CINE, center_dir.name),
                "labels_present": labels_present,
                "has_scar": bool(2221 in labels_present),
                "has_edema": False,
                "shape": shape,
                "spacing": spacing,
            })
    return manifest


def assign_folds(records: list[dict[str, Any]], num_folds: int, seed: int) -> list[dict[str, Any]]:
    if not records:
        return records
    candidates = _candidate_strata(records)
    strat_labels = None
    for candidate in candidates:
        if _min_count(candidate) >= num_folds:
            strat_labels = candidate
            break
    if strat_labels is None:
        strat_labels = [r["center"] for r in records]

    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(records), dtype=np.int32)
    for fold_id, (_, val_idx) in enumerate(splitter.split(dummy_x, strat_labels)):
        for index in val_idx:
            records[index]["fold"] = int(fold_id)
    return records


def _min_count(labels: list[str]) -> int:
    counts = Counter(labels)
    return min(counts.values()) if counts else 0


def _candidate_strata(records: list[dict[str, Any]]) -> list[list[str]]:
    track = records[0]["track"]
    if track == TRACK_MYOPS:
        return [
            [f'{r["center"]}_scar{int(r["has_scar"])}_edema{int(r["has_edema"])}' for r in records],
            [f'{r["center"]}_edema{int(r["has_edema"])}' for r in records],
            [f'{r["center"]}_scar{int(r["has_scar"])}' for r in records],
            [r["center"] for r in records],
        ]
    return [
        [f'{r["center"]}_scar{int(r["has_scar"])}' for r in records],
        [r["center"] for r in records],
    ]


def summarize_manifest(records: list[dict[str, Any]]) -> dict[str, Any]:
    track_counter = Counter(r["track"] for r in records)
    center_counter = Counter((r["track"], r["center"]) for r in records)
    modality_counter = Counter()
    for r in records:
        if r["track"] == TRACK_MYOPS:
            modality_counter["+".join(sorted(r["available_modalities"]))] += 1
    return {
        "num_cases": len(records),
        "tracks": dict(track_counter),
        "centers": {f"{t}:{c}": n for (t, c), n in center_counter.items()},
        "myops_modality_patterns": dict(modality_counter),
    }


def write_manifests(
    myops_records: list[dict[str, Any]], cine_records: list[dict[str, Any]], output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = myops_records + cine_records
    write_jsonl(myops_records, output_dir / "myops_manifest.jsonl")
    write_jsonl(cine_records, output_dir / "cinemyops_manifest.jsonl")
    write_jsonl(combined, output_dir / "combined_manifest.jsonl")
