from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import binary_dilation

from myops.data.edema_transforms import augment, center_crop


def _load_cache(cache_root, case_id):
    pt = Path(cache_root) / "myops" / case_id / "cache.pt"
    return torch.load(str(pt), map_location="cpu", weights_only=False)


def _load_coarse(coarse_root, case_id):
    pt = Path(coarse_root) / "myops" / (case_id + ".pt")
    return torch.load(str(pt), map_location="cpu", weights_only=False)


def _to_edema_label(fine_label):
    """Convert fine_label (0-5) to edema 3-class: 0=bg, 1=myo, 2=edema+scar zone."""
    out = np.zeros_like(fine_label, dtype=np.int64)
    out[fine_label == 1] = 1  # myo
    out[fine_label == 4] = 2  # edema
    out[fine_label == 5] = 2  # scar → edema (scar ⊂ edema)
    return out


def _to_onehot(label, num_classes=3):
    """Convert integer label to one-hot [C, H, W]."""
    h, w = label.shape
    onehot = np.zeros((num_classes, h, w), dtype=np.float32)
    for c in range(num_classes):
        onehot[c] = (label == c).astype(np.float32)
    return onehot


class EdemaSliceDataset(Dataset):
    def __init__(self, records, cache_root, coarse_root, split="train", dim=192):
        self.split = split
        self.dim = dim
        self.rng = np.random.default_rng(3407)
        self.items = []

        for record in records:
            case_id = record["case_id"]
            payload = _load_cache(cache_root, case_id)
            coarse = _load_coarse(coarse_root, case_id)

            image = np.asarray(payload["image"], dtype=np.float32)
            fine_label = np.asarray(payload["fine_label"], dtype=np.int16)
            coarse_label = np.asarray(coarse["label"], dtype=np.int16)
            cardiac_mask_raw = (coarse_label > 0)
            cardiac_mask = binary_dilation(cardiac_mask_raw, iterations=3).astype(np.float32)

            num_slices = image.shape[1]
            for z in range(num_slices):
                lge = image[0, z]
                c0 = image[1, z]
                t2 = image[2, z]
                mask = cardiac_mask[z]
                edema_lab = _to_edema_label(fine_label[z])

                has_edema = bool((edema_lab == 2).any())
                has_myo = bool((edema_lab == 1).any())

                if split == "train" and not has_myo and self.rng.random() < 0.5:
                    continue

                self.items.append({
                    "lge": lge, "c0": c0, "t2": t2, "mask": mask, "label": edema_lab,
                    "case_id": case_id, "slice_idx": z, "has_edema": has_edema,
                })

        if split == "train":
            self.weights = [
                12.0 if item["has_edema"] else (2.0 if (item["label"] > 0).any() else 1.0)
                for item in self.items
            ]

        print(f"  EdemaSliceDataset ({split}): {len(self.items)} slices from {len(records)} cases")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        lge = item["lge"].copy()
        c0 = item["c0"].copy()
        t2 = item["t2"].copy()
        mask = item["mask"].copy()
        label = item["label"].copy()

        channels = [lge, c0, t2, mask]

        if self.split == "train":
            channels, label = augment(channels, label, self.rng, dim=self.dim, n_intensity_ch=3)
        else:
            channels, label = center_crop(channels, label, self.dim)

        lge_t = torch.from_numpy(channels[0][None].copy()).float()
        c0_t = torch.from_numpy(channels[1][None].copy()).float()
        t2_t = torch.from_numpy(channels[2][None].copy()).float()
        mask_t = torch.from_numpy(channels[3][None].copy()).float()
        label_t = torch.from_numpy(label.copy()).long()
        label_onehot = torch.from_numpy(_to_onehot(label, 3)).float()

        return {
            "lge": lge_t,
            "c0": c0_t,
            "t2": t2_t,
            "cardiac_mask": mask_t,
            "label": label_t,
            "label_onehot": label_onehot,
            "case_id": item["case_id"],
            "slice_idx": item["slice_idx"],
        }
