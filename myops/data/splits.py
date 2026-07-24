from __future__ import annotations

from myops.data.labels import EDEMA_CENTERS, TRACK_MYOPS


def split_records_by_fold(records: list[dict], fold: int) -> tuple[list[dict], list[dict]]:
    train_records = [r for r in records if int(r["fold"]) != int(fold)]
    val_records = [r for r in records if int(r["fold"]) == int(fold)]
    return train_records, val_records


def filter_records(records: list[dict], track: str) -> list[dict]:
    return [r for r in records if r["track"] == track]


def split_edema_records_by_fold(records: list[dict], fold: int) -> tuple[list[dict], list[dict]]:
    edema_records = [r for r in records if r.get("center") in EDEMA_CENTERS and r.get("track") == TRACK_MYOPS]
    train = [r for r in edema_records if int(r["fold"]) != int(fold)]
    val = [r for r in edema_records if int(r["fold"]) == int(fold)]
    return train, val
