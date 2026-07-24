from __future__ import annotations

from typing import Any

import numpy as np

TRACK_MYOPS = "myops"
TRACK_CINE = "cinemyops"

EDEMA_CENTERS = {"CenterB", "CenterC"}

STAGE_COARSE = "coarse"
STAGE_FINE = "fine"

MYOPS_MODALITIES = ["LGE", "C0", "T2"]
CINE_MODALITIES = ["Cine"]

MYOPS_COARSE_CLASS_ORDER = ["ring_myo", "lv", "rv"]
MYOPS_FINE_CLASS_ORDER = ["myo", "lv", "rv", "edema", "scar"]

CINE_COARSE_CLASS_ORDER = ["ring_myo", "lv"]
CINE_FINE_CLASS_ORDER = ["myo", "lv", "scar"]

OFFICIAL_LABELS = {
    "background": 0,
    "myo": 200,
    "lv": 500,
    "rv": 600,
    "edema": 1220,
    "scar": 2221,
}

SUPERVISION_BY_CENTER = {
    TRACK_MYOPS: {
        STAGE_COARSE: {
            "CenterA": {"ring_myo": 1, "lv": 1, "rv": 0},
            "CenterB": {"ring_myo": 1, "lv": 1, "rv": 1},
            "CenterC": {"ring_myo": 1, "lv": 1, "rv": 1},
            "CenterE": {"ring_myo": 1, "lv": 1, "rv": 1},
            "CenterF": {"ring_myo": 1, "lv": 1, "rv": 1},
            "CenterG": {"ring_myo": 1, "lv": 1, "rv": 1},
            "CenterH": {"ring_myo": 0, "lv": 0, "rv": 0},
            "inference": {"ring_myo": 0, "lv": 0, "rv": 0},
        },
        STAGE_FINE: {
            "CenterA": {"myo": 1, "lv": 1, "rv": 0, "edema": 0, "scar": 1},
            "CenterB": {"myo": 1, "lv": 1, "rv": 1, "edema": 1, "scar": 1},
            "CenterC": {"myo": 1, "lv": 1, "rv": 1, "edema": 1, "scar": 1},
            "CenterE": {"myo": 1, "lv": 1, "rv": 1, "edema": 0, "scar": 1},
            "CenterF": {"myo": 1, "lv": 1, "rv": 1, "edema": 0, "scar": 1},
            "CenterG": {"myo": 1, "lv": 1, "rv": 1, "edema": 0, "scar": 1},
            "CenterH": {"myo": 0, "lv": 0, "rv": 0, "edema": 0, "scar": 1},
            "inference": {"myo": 0, "lv": 0, "rv": 0, "edema": 0, "scar": 0},
        },
    },
    TRACK_CINE: {
        STAGE_COARSE: {
            "center_alpha": {"ring_myo": 1, "lv": 1},
            "center_beta": {"ring_myo": 1, "lv": 1},
            "inference": {"ring_myo": 0, "lv": 0},
        },
        STAGE_FINE: {
            "center_alpha": {"myo": 1, "lv": 1, "scar": 1},
            "center_beta": {"myo": 1, "lv": 1, "scar": 1},
            "inference": {"myo": 0, "lv": 0, "scar": 0},
        },
    },
}

CENTER_DOMAIN_ID = {
    TRACK_MYOPS: {
        "CenterA": 0, "CenterB": 1, "CenterC": 2, "CenterE": 3,
        "CenterF": 4, "CenterG": 5, "CenterH": 6, "inference": -1,
    },
    TRACK_CINE: {
        "center_alpha": 0, "center_beta": 1, "inference": -1,
    },
}

DEFAULT_CLASS_WEIGHTS = {
    TRACK_MYOPS: {
        STAGE_COARSE: [1.4, 1.0, 1.0],
        STAGE_FINE: [1.0, 1.0, 0.8, 2.4, 2.8],
    },
    TRACK_CINE: {
        STAGE_COARSE: [1.2, 1.0],
        STAGE_FINE: [1.0, 1.0, 2.6],
    },
}

DEFAULT_THRESHOLDS = {
    TRACK_MYOPS: {
        STAGE_COARSE: [0.5, 0.5, 0.5],
        STAGE_FINE: [0.5, 0.5, 0.5, 0.3, 0.3],
    },
    TRACK_CINE: {
        STAGE_COARSE: [0.5, 0.5],
        STAGE_FINE: [0.5, 0.5, 0.3],
    },
}


def modalities_for_track(track: str) -> list[str]:
    if track == TRACK_MYOPS:
        return MYOPS_MODALITIES
    if track == TRACK_CINE:
        return CINE_MODALITIES
    raise ValueError(f"Unknown track: {track}")


def class_order_for_track(track: str, stage: str) -> list[str]:
    if track == TRACK_MYOPS and stage == STAGE_COARSE:
        return MYOPS_COARSE_CLASS_ORDER
    if track == TRACK_MYOPS and stage == STAGE_FINE:
        return MYOPS_FINE_CLASS_ORDER
    if track == TRACK_CINE and stage == STAGE_COARSE:
        return CINE_COARSE_CLASS_ORDER
    if track == TRACK_CINE and stage == STAGE_FINE:
        return CINE_FINE_CLASS_ORDER
    raise ValueError(f"Unknown track/stage: {track}/{stage}")


def num_classes(track: str, stage: str) -> int:
    return len(class_order_for_track(track, stage))


def train_label_map_for_track(track: str, stage: str) -> dict[str, int]:
    return {name: idx + 1 for idx, name in enumerate(class_order_for_track(track, stage))}


def official_to_train_labels(label: np.ndarray, track: str, stage: str = STAGE_FINE) -> np.ndarray:
    label = label.astype(np.int32, copy=True)
    mapped = np.zeros_like(label, dtype=np.int16)
    if stage == STAGE_FINE:
        for name, train_id in train_label_map_for_track(track, stage).items():
            mapped[label == OFFICIAL_LABELS[name]] = train_id
        return mapped
    if track == TRACK_MYOPS:
        ring_mask = np.isin(label, [OFFICIAL_LABELS["myo"], OFFICIAL_LABELS["edema"], OFFICIAL_LABELS["scar"]])
        mapped[ring_mask] = 1
        mapped[label == OFFICIAL_LABELS["lv"]] = 2
        mapped[label == OFFICIAL_LABELS["rv"]] = 3
        return mapped
    if track == TRACK_CINE:
        ring_mask = np.isin(label, [OFFICIAL_LABELS["myo"], OFFICIAL_LABELS["scar"]])
        mapped[ring_mask] = 1
        mapped[label == OFFICIAL_LABELS["lv"]] = 2
        return mapped
    raise ValueError(f"Unknown track/stage: {track}/{stage}")


def train_to_official_labels(label: np.ndarray, track: str, stage: str = STAGE_FINE) -> np.ndarray:
    label = label.astype(np.int32, copy=True)
    official = np.zeros_like(label, dtype=np.int32)
    if stage != STAGE_FINE:
        raise ValueError("Only fine-stage labels can be exported to official labels.")
    for name, train_id in train_label_map_for_track(track, stage).items():
        official[label == train_id] = OFFICIAL_LABELS[name]
    return official


def supervision_mask(track: str, center: str, stage: str) -> list[float]:
    center_rules = SUPERVISION_BY_CENTER[track][stage][center]
    return [float(center_rules[name]) for name in class_order_for_track(track, stage)]


def modality_presence_mask(track: str, modalities: list[str]) -> list[float]:
    expected = modalities_for_track(track)
    return [1.0 if modality in modalities else 0.0 for modality in expected]


def center_domain_id(track: str, center: str) -> int:
    return int(CENTER_DOMAIN_ID[track].get(center, -1))


def default_class_weights(track: str, stage: str) -> list[float]:
    return [float(v) for v in DEFAULT_CLASS_WEIGHTS[track][stage]]


def default_thresholds(track: str, stage: str) -> list[float]:
    return [float(v) for v in DEFAULT_THRESHOLDS[track][stage]]


def class_thresholds_for_track(
    track: str, stage: str, raw_thresholds: Any, default_threshold: float,
) -> list[float]:
    class_names = class_order_for_track(track, stage)
    thresholds = [float(default_threshold)] * len(class_names)
    if raw_thresholds is None:
        return thresholds
    if isinstance(raw_thresholds, (list, tuple)):
        for index, value in enumerate(raw_thresholds[: len(thresholds)]):
            thresholds[index] = float(value)
        return thresholds
    if isinstance(raw_thresholds, dict):
        for index, class_name in enumerate(class_names):
            if class_name in raw_thresholds:
                thresholds[index] = float(raw_thresholds[class_name])
        return thresholds
    return thresholds


def label_stats(label: np.ndarray, track: str, stage: str = STAGE_FINE) -> dict[str, Any]:
    order = class_order_for_track(track, stage)
    label_map = train_label_map_for_track(track, stage)
    return {name: int((label == label_map[name]).sum()) for name in order}


def filter_edema_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("center") in EDEMA_CENTERS and r.get("track") == TRACK_MYOPS]
