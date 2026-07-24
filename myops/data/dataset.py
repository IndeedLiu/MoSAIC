from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import map_coordinates, gaussian_filter, binary_dilation
from torch.utils.data import Dataset

from myops.data.preprocessing import cache_path, select_cine_frame_indices
from myops.data.labels import TRACK_CINE, TRACK_MYOPS
from myops.data.transforms import augment, center_crop
from myops.utils.image import center_crop_or_pad, compute_bbox
from myops.utils.io import torch_load


def _build_presence_maps(mask: list[float], shape_2d: tuple[int, int]) -> np.ndarray:
    return np.stack(
        [np.full(shape_2d, float(value), dtype=np.float32) for value in mask], axis=0,
    )


def _center_crop_or_pad_channels(image: np.ndarray, output_shape: list[int]) -> np.ndarray:
    if image.ndim == 3:
        return np.stack(
            [center_crop_or_pad(ch, output_shape, pad_value=0.0) for ch in image], axis=0,
        )
    raise ValueError(f"Unsupported image rank: {image.shape}")


def _elastic_deform_2d(
    image: np.ndarray, label: np.ndarray, rng: np.random.Generator,
    alpha: float = 150.0, sigma: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[-2:]
    dx = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma) * alpha
    dy = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma) * alpha
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    coords = [y + dy, x + dx]
    warped_image = np.stack(
        [map_coordinates(image[c], coords, order=1, mode="reflect") for c in range(image.shape[0])],
        axis=0,
    )
    warped_label = map_coordinates(label, coords, order=0, mode="constant", cval=0)
    return warped_image, warped_label


def _augment_2d(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
    intensity_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        image = np.flip(image, axis=-1).copy()
        label = np.flip(label, axis=-1).copy()
    if rng.random() < 0.5:
        image = np.flip(image, axis=-2).copy()
        label = np.flip(label, axis=-2).copy()
    rot_k = int(rng.integers(0, 4))
    if rot_k:
        image = np.rot90(image, k=rot_k, axes=(-2, -1)).copy()
        label = np.rot90(label, k=rot_k, axes=(-2, -1)).copy()
    if rng.random() < 0.15:
        alpha = rng.uniform(50.0, 100.0)
        sigma = rng.uniform(6.0, 10.0)
        image, label = _elastic_deform_2d(image, label, rng, alpha=alpha, sigma=sigma)
    if rng.random() < 0.3:
        gamma = rng.uniform(0.7, 1.5)
        for c in range(intensity_channels or image.shape[0]):
            ch = image[c]
            mn, mx = ch.min(), ch.max()
            if mx - mn > 1e-8:
                ch_norm = (ch - mn) / (mx - mn)
                image[c] = np.power(ch_norm, gamma) * (mx - mn) + mn
    if rng.random() < 0.2:
        noise_sigma = rng.uniform(0.01, 0.05)
        channels = int(intensity_channels or image.shape[0])
        image[:channels] = image[:channels] + rng.normal(
            0, noise_sigma, size=image[:channels].shape,
        ).astype(np.float32)
    return image, label


def _augment_2d_edema(
    image: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
    intensity_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        image = np.flip(image, axis=-1).copy()
        label = np.flip(label, axis=-1).copy()
    if rng.random() < 0.5:
        image = np.flip(image, axis=-2).copy()
        label = np.flip(label, axis=-2).copy()
    rot_k = int(rng.integers(0, 4))
    if rot_k:
        image = np.rot90(image, k=rot_k, axes=(-2, -1)).copy()
        label = np.rot90(label, k=rot_k, axes=(-2, -1)).copy()
    if rng.random() < 0.30:
        alpha = rng.uniform(80.0, 200.0)
        sigma = rng.uniform(6.0, 10.0)
        image, label = _elastic_deform_2d(image, label, rng, alpha=alpha, sigma=sigma)
    if rng.random() < 0.5:
        gamma = rng.uniform(0.6, 1.6)
        for c in range(intensity_channels or image.shape[0]):
            ch = image[c]
            mn, mx = ch.min(), ch.max()
            if mx - mn > 1e-8:
                ch_norm = (ch - mn) / (mx - mn)
                image[c] = np.power(ch_norm, gamma) * (mx - mn) + mn
    if rng.random() < 0.4:
        noise_sigma = rng.uniform(0.01, 0.06)
        channels = int(intensity_channels or image.shape[0])
        image[:channels] = image[:channels] + rng.normal(
            0, noise_sigma, size=image[:channels].shape,
        ).astype(np.float32)
    return image, label


_coarse_prior_cache: dict[str, np.ndarray] = {}


def _resolve_coarse_prior(
    payload: dict[str, Any], coarse_prediction_root: str | Path | None, track: str, case_id: str,
) -> np.ndarray:
    cache_key = f"{track}:{case_id}"
    if cache_key in _coarse_prior_cache:
        return _coarse_prior_cache[cache_key]
    fallback = payload["coarse_label"].astype(np.int16)
    if coarse_prediction_root is None:
        _coarse_prior_cache[cache_key] = fallback
        return fallback
    prediction_path = Path(coarse_prediction_root) / track / f"{case_id}.pt"
    if not prediction_path.exists():
        _coarse_prior_cache[cache_key] = fallback
        return fallback
    prediction_payload = torch_load(prediction_path)
    if isinstance(prediction_payload, dict) and "label" in prediction_payload:
        result = np.asarray(prediction_payload["label"]).astype(np.int16)
        _coarse_prior_cache[cache_key] = result
        return result
    _coarse_prior_cache[cache_key] = fallback
    return fallback


def _image_volume_from_payload(payload: dict[str, Any], track: str) -> np.ndarray:
    if track == TRACK_MYOPS:
        return np.asarray(payload["image"], dtype=np.float32)
    if "cine_features" in payload:
        return np.asarray(payload["cine_features"], dtype=np.float32)
    return np.asarray(payload["ref_image"], dtype=np.float32)[None]


def _cine_sequence_from_payload(payload: dict[str, Any], frame_count: int = 20) -> np.ndarray:
    cine = np.asarray(payload["cine"], dtype=np.float32)
    if cine.ndim != 4:
        raise ValueError(f"Expected cached cine as [T,Z,H,W], got {cine.shape}")
    indices = payload.get("selected_frame_indices")
    if not indices:
        indices = select_cine_frame_indices(
            cine.shape[0],
            int(payload.get("reference_frame_index", 0)),
            float(payload.get("cine_frame_fraction", 2.0 / 3.0)),
            int(frame_count),
        )
    indices = [int(i) % cine.shape[0] for i in indices]
    if frame_count > 0:
        indices = indices[:frame_count]
        while len(indices) < frame_count:
            indices.append(indices[-1] if indices else 0)
    return cine[np.asarray(indices, dtype=np.int64)]


class CoarseSliceDataset(Dataset):
    def __init__(
        self, records: list[dict[str, Any]], cache_root: str | Path,
        split: str, image_size: list[int],
        z_spacing_augment: bool = False,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.split = split
        self.image_size = [int(v) for v in image_size]
        self.rng = np.random.default_rng(3407)
        self._z_spacing_augment = z_spacing_augment
        self.items: list[dict[str, Any]] = []
        self.sample_weights: list[float] = []
        self._payload_cache: dict[str, dict[str, Any]] = {}

        for record in records:
            key = f'{record["track"]}:{record["case_id"]}'
            payload = torch_load(cache_path(self.cache_root, record["track"], record["case_id"]))
            supervision = np.asarray(payload["coarse_supervision_mask"], dtype=np.float32)
            if float(supervision.sum()) <= 0.0:
                continue
            self._payload_cache[key] = payload
            label = np.asarray(payload["coarse_label"], dtype=np.int16)
            for slice_idx in range(label.shape[0]):
                has_positive = bool((label[slice_idx] > 0).any())
                if self.split == "train" and (not has_positive) and self.rng.random() < 0.6:
                    continue
                self.items.append({
                    "track": record["track"], "case_id": record["case_id"],
                    "center": record["center"], "slice_idx": int(slice_idx),
                })
                self.sample_weights.append(2.0 if has_positive else 1.0)
        print(f"  Preloaded {len(self._payload_cache)} cases into memory")

    def __len__(self) -> int:
        return len(self.items)

    def _get_payload(self, track: str, case_id: str) -> dict[str, Any]:
        key = f"{track}:{case_id}"
        if key in self._payload_cache:
            return self._payload_cache[key]
        payload = torch_load(cache_path(self.cache_root, track, case_id))
        self._payload_cache[key] = payload
        return payload

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index]
        payload = self._get_payload(item["track"], item["case_id"])
        slice_idx = int(item["slice_idx"])

        image_volume = _image_volume_from_payload(payload, item["track"])
        coarse_label = np.asarray(payload["coarse_label"], dtype=np.int16)

        if self._z_spacing_augment and self.split == "train" and self.rng.random() < 0.5:
            from scipy.ndimage import zoom as nd_zoom
            z_factor = float(self.rng.uniform(0.3, 3.0))
            if abs(z_factor - 1.0) >= 0.05:
                image_volume = nd_zoom(image_volume, [1, z_factor, 1, 1], order=1)
                coarse_label = nd_zoom(coarse_label.astype(np.float32), [z_factor, 1, 1], order=0).astype(np.int16)
                slice_idx = max(0, min(int(round(slice_idx * z_factor)), image_volume.shape[1] - 1))

        image = image_volume[:, slice_idx]
        label = coarse_label[slice_idx]
        presence = _build_presence_maps(list(payload["modality_presence_mask"]), tuple(image.shape[-2:]))
        image = np.concatenate([image, presence], axis=0)

        if self.split == "train":
            image, label = _augment_2d(image, label, self.rng)

        image = _center_crop_or_pad_channels(image, self.image_size)
        label = center_crop_or_pad(label, self.image_size, pad_value=0)
        supervision = np.asarray(payload["coarse_supervision_mask"], dtype=np.float32)

        return {
            "image": torch.from_numpy(image).float(),
            "label": torch.from_numpy(label).long(),
            "supervision_mask": torch.from_numpy(supervision).float(),
            "case_id": item["case_id"], "center": item["center"],
            "slice_idx": slice_idx, "track": item["track"],
        }


def _z_spacing_zoom(
    cine_volume: np.ndarray, label_volume: np.ndarray, coarse_prior: np.ndarray,
    slice_idx: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Randomly zoom the Z axis to simulate different slice spacings."""
    from scipy.ndimage import zoom as nd_zoom
    z_factor = float(rng.uniform(0.3, 3.0))
    if abs(z_factor - 1.0) < 0.05:
        return cine_volume, label_volume, coarse_prior, slice_idx
    cine_zoomed = nd_zoom(cine_volume, [1, z_factor, 1, 1], order=1)
    label_zoomed = nd_zoom(label_volume.astype(np.float32), [z_factor, 1, 1], order=0).astype(np.int16)
    coarse_zoomed = nd_zoom(coarse_prior.astype(np.float32), [z_factor, 1, 1], order=0).astype(np.int16)
    new_z = cine_zoomed.shape[1]
    new_idx = max(0, min(int(round(slice_idx * z_factor)), new_z - 1))
    return cine_zoomed, label_zoomed, coarse_zoomed, new_idx


class FineSliceDataset(Dataset):
    def __init__(
        self, records: list[dict[str, Any]], cache_root: str | Path,
        split: str, image_size: list[int],
        coarse_prediction_root: str | Path | None = None,
        crop_margin: list[int] | None = None,
        cine_hybrid: bool = False,
        cine_frame_count: int = 20,
        edema_mode: bool = False,
        z_spacing_augment: bool = False,
        channel_order: list[int] | None = None,
        disable_coarse_prior: bool = False,
    ) -> None:
        self.disable_coarse_prior = bool(disable_coarse_prior)
        self.cache_root = Path(cache_root)
        self.split = split
        self.image_size = [int(v) for v in image_size]
        self.coarse_prediction_root = Path(coarse_prediction_root) if coarse_prediction_root is not None else None
        self.crop_margin = crop_margin or [1, 16, 16]
        self.cine_hybrid = bool(cine_hybrid)
        self.cine_frame_count = int(cine_frame_count)
        self.edema_mode = bool(edema_mode)
        self.z_spacing_augment = bool(z_spacing_augment)
        self.channel_order = channel_order
        self.rng = np.random.default_rng(3407)
        self.items: list[dict[str, Any]] = []
        self.sample_weights: list[float] = []
        self.sample_groups: list[str] = []
        self._payload_cache: dict[str, dict[str, Any]] = {}

        for record in records:
            key = f'{record["track"]}:{record["case_id"]}'
            payload = torch_load(cache_path(self.cache_root, record["track"], record["case_id"]))
            self._payload_cache[key] = payload
            supervision = np.asarray(payload["fine_supervision_mask"], dtype=np.float32)
            if float(supervision.sum()) <= 0.0 and self.split != "infer":
                continue
            coarse_prior = _resolve_coarse_prior(payload, self.coarse_prediction_root, record["track"], record["case_id"])
            if self.disable_coarse_prior:
                # Ablation: no Stage-1 cascade. Keep the whole slice instead of the
                # prior-derived ROI so the fine model gets no anatomical conditioning.
                prior_bbox = [[0, int(s)] for s in coarse_prior.shape]
            else:
                prior_bbox = compute_bbox(coarse_prior > 0, margin=self.crop_margin)
            fine_label = np.asarray(payload["fine_label"], dtype=np.int16)
            if record["track"] == TRACK_MYOPS:
                supervised_lesion_ids = [
                    cid for cid, sup in ((4, supervision[3]), (5, supervision[4])) if float(sup) > 0.5
                ]
            else:
                supervised_lesion_ids = [3] if len(supervision) >= 3 and float(supervision[2]) > 0.5 else []
            z0, z1 = prior_bbox[0]
            for slice_idx in range(z0, z1):
                label_slice = fine_label[slice_idx]
                has_edema = bool(record["track"] == TRACK_MYOPS and 4 in supervised_lesion_ids and np.any(label_slice == 4))
                has_scar = bool(np.any(label_slice == 5)) if record["track"] == TRACK_MYOPS else bool(np.any(label_slice == 3))
                has_scar = bool(has_scar and ((5 in supervised_lesion_ids) if record["track"] == TRACK_MYOPS else bool(supervised_lesion_ids)))
                has_lesion = bool(has_edema or has_scar)
                has_positive = bool((label_slice > 0).any())
                if self.split == "train" and (not has_positive) and self.rng.random() < 0.5:
                    continue
                if self.edema_mode:
                    sample_group = "edema" if has_edema else ("scar" if has_scar else ("anatomy" if has_positive else "background"))
                else:
                    sample_group = "scar" if has_scar else ("edema" if has_edema else ("anatomy" if has_positive else "background"))
                self.items.append({
                    "track": record["track"], "case_id": record["case_id"],
                    "center": record["center"], "slice_idx": int(slice_idx),
                    "crop_bbox": prior_bbox, "sample_group": sample_group,
                })
                if self.edema_mode:
                    self.sample_weights.append(12.0 if has_edema else (4.0 if has_lesion else (2.0 if has_positive else 1.0)))
                else:
                    self.sample_weights.append(8.0 if has_lesion else (2.0 if has_positive else 1.0))
                self.sample_groups.append(sample_group)
        print(f"  Preloaded {len(self._payload_cache)} cases into memory")

    def _get_payload(self, track: str, case_id: str) -> dict[str, Any]:
        key = f"{track}:{case_id}"
        if key in self._payload_cache:
            return self._payload_cache[key]
        payload = torch_load(cache_path(self.cache_root, track, case_id))
        self._payload_cache[key] = payload
        return payload

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index]
        payload = self._get_payload(item["track"], item["case_id"])
        slice_idx = int(item["slice_idx"])
        crop_bbox = item["crop_bbox"]
        _, y_range, x_range = crop_bbox
        y0, y1 = y_range
        x0, x1 = x_range

        coarse_prior = _resolve_coarse_prior(
            payload, self.coarse_prediction_root, item["track"], item["case_id"],
        ).astype(np.float32)
        label_volume = np.asarray(payload["fine_label"], dtype=np.int16)
        if self.disable_coarse_prior:
            coarse_prior = np.zeros_like(coarse_prior, dtype=np.float32)
        coarse_slice = coarse_prior[slice_idx, y0:y1, x0:x1][None]

        if item["track"] == TRACK_CINE and self.cine_hybrid:
            image_volume = _cine_sequence_from_payload(payload, self.cine_frame_count)

            if self.z_spacing_augment and self.split == "train" and self.rng.random() < 0.5:
                image_volume, label_volume, coarse_prior, slice_idx = _z_spacing_zoom(
                    image_volume, label_volume, coarse_prior, slice_idx, self.rng,
                )
                coarse_slice = coarse_prior[slice_idx, y0:y1, x0:x1][None]

            image = image_volume[:, slice_idx, y0:y1, x0:x1]
            image = np.concatenate([image, coarse_slice], axis=0)
            intensity_channels = self.cine_frame_count
        else:
            image_volume = _image_volume_from_payload(payload, item["track"])
            presence_mask = list(payload["modality_presence_mask"])
            if self.channel_order is not None:
                image_volume = image_volume[self.channel_order]
                presence_mask = [presence_mask[i] for i in self.channel_order]
            image = image_volume[:, slice_idx, y0:y1, x0:x1]
            presence = _build_presence_maps(presence_mask, tuple(image.shape[-2:]))
            image = np.concatenate([image, presence, coarse_slice], axis=0)
            intensity_channels = image_volume.shape[0]

        label = label_volume[slice_idx, y0:y1, x0:x1]

        if self.split == "train":
            if self.edema_mode:
                image, label = _augment_2d_edema(image, label, self.rng, intensity_channels=intensity_channels)
            else:
                image, label = _augment_2d(image, label, self.rng, intensity_channels=intensity_channels)

        image = _center_crop_or_pad_channels(image, self.image_size)
        label = center_crop_or_pad(label, self.image_size, pad_value=0)
        supervision = np.asarray(payload["fine_supervision_mask"], dtype=np.float32)

        return {
            "image": torch.from_numpy(image).float(),
            "label": torch.from_numpy(label).long(),
            "supervision_mask": torch.from_numpy(supervision).float(),
            "case_id": item["case_id"], "center": item["center"],
            "slice_idx": slice_idx, "track": item["track"],
            "crop_bbox": crop_bbox,
        }


# ---------------------------------------------------------------------------
# EdemaSliceDataset (from MyoPS-edema)
# ---------------------------------------------------------------------------

def _load_cache(cache_root, case_id):
    pt = Path(cache_root) / "myops" / case_id / "cache.pt"
    return torch.load(str(pt), map_location="cpu", weights_only=False)


def _load_coarse(coarse_root, case_id):
    pt = Path(coarse_root) / "myops" / (case_id + ".pt")
    return torch.load(str(pt), map_location="cpu", weights_only=False)


def _to_edema_label(fine_label, zone: bool = True):
    """Convert fine_label (0-5) to edema 3-class: 0=bg, 1=myo, 2=edema target.

    With ``zone=True`` (default) class 2 is the *edema zone* edema union scar, which
    is simply connected and therefore better posed than the edema annulus alone.
    With ``zone=False`` class 2 is edema excluding scar -- the ablation baseline.
    """
    out = np.zeros_like(fine_label, dtype=np.int64)
    out[fine_label == 1] = 1  # myo
    out[fine_label == 4] = 2  # edema
    if zone:
        out[fine_label == 5] = 2  # scar -> edema (scar is a subset of edema)
    return out


def _to_onehot(label, num_classes=3):
    """Convert integer label to one-hot [C, H, W]."""
    h, w = label.shape
    onehot = np.zeros((num_classes, h, w), dtype=np.float32)
    for c in range(num_classes):
        onehot[c] = (label == c).astype(np.float32)
    return onehot


class EdemaSliceDataset(Dataset):
    def __init__(self, records, cache_root, coarse_root, split="train", dim=192, zone=True):
        self.split = split
        self.dim = dim
        self.zone = bool(zone)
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
                edema_lab = _to_edema_label(fine_label[z], zone=self.zone)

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
