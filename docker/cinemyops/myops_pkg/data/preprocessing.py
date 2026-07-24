from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from myops.data.labels import (
    MYOPS_MODALITIES,
    STAGE_COARSE,
    STAGE_FINE,
    TRACK_CINE,
    TRACK_MYOPS,
    official_to_train_labels,
)
from myops.utils.image import center_crop_or_pad, compute_bbox, resample_nd, robust_zscore
from myops.utils.io import load_nifti, torch_save


def cache_path(cache_dir: str | Path, track: str, case_id: str) -> Path:
    return Path(cache_dir) / track / case_id / "cache.pt"


def _transpose_to_zhw(array: np.ndarray) -> np.ndarray:
    if array.ndim != 3:
        raise ValueError(f"Expected 3D array, got {array.shape}")
    return np.transpose(array, (2, 0, 1))


def _sitk_to_xyz(image: sitk.Image) -> np.ndarray:
    array_zyx = sitk.GetArrayFromImage(image)
    return np.transpose(array_zyx, (2, 1, 0))


def _initial_transform(fixed: sitk.Image, moving: sitk.Image, mode: str) -> sitk.Transform:
    if mode == "affine":
        transform = sitk.AffineTransform(3)
    else:
        transform = sitk.Euler3DTransform()
    return sitk.CenteredTransformInitializer(
        fixed, moving, transform, sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )


def _register_2d_slice(
    fixed_slice: sitk.Image, moving_slice: sitk.Image, mode: str,
) -> tuple[sitk.Image, sitk.Transform]:
    if mode == "affine":
        transform = sitk.AffineTransform(2)
    else:
        transform = sitk.Euler2DTransform()
    initial = sitk.CenteredTransformInitializer(
        fixed_slice, moving_slice, transform, sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.15)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=100,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(initial, inPlace=False)
    final_transform = registration.Execute(fixed_slice, moving_slice)
    resampled = sitk.Resample(moving_slice, fixed_slice, final_transform, sitk.sitkLinear, 0.0, moving_slice.GetPixelID())
    return resampled, final_transform


def _register_to_reference(
    moving_path: str | Path, fixed_path: str | Path, mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    fixed = sitk.ReadImage(str(fixed_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)

    min_dim = min(fixed.GetSize()[2], moving.GetSize()[2])
    if min_dim < 4:
        num_slices = moving.GetSize()[2]
        registered_slices = []
        for z in range(num_slices):
            fixed_z = min(z, fixed.GetSize()[2] - 1)
            f_slice = fixed[:, :, fixed_z]
            m_slice = moving[:, :, z]
            try:
                reg_slice, _ = _register_2d_slice(f_slice, m_slice, mode)
            except Exception:
                reg_slice = sitk.Resample(m_slice, f_slice, sitk.Euler2DTransform(), sitk.sitkLinear, 0.0)
            registered_slices.append(sitk.GetArrayFromImage(reg_slice))
        result = np.stack(registered_slices, axis=0)
        result = np.transpose(result, (2, 1, 0))
        qc = {"status": "ok", "mode": f"{mode}_2d_fallback", "slices": num_slices}
        return result.astype(np.float32), qc

    initial = _initial_transform(fixed, moving, mode)
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.1)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=100,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(initial, inPlace=False)
    transform = registration.Execute(fixed, moving)
    resampled = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0, moving.GetPixelID())
    qc = {
        "status": "ok", "mode": mode,
        "metric": float(registration.GetMetricValue()),
        "iterations": int(registration.GetOptimizerIteration()),
    }
    return _sitk_to_xyz(resampled).astype(np.float32), qc


def _registration_enabled(config: dict[str, Any] | None) -> bool:
    return bool((config or {}).get("enabled", False))


def _registration_mode(config: dict[str, Any] | None) -> str:
    mode = str((config or {}).get("mode", "rigid")).lower()
    return "affine" if mode == "affine" else "rigid"


def _reference_modality(config: dict[str, Any] | None) -> str:
    return str((config or {}).get("reference_modality", "LGE"))


def _load_myops_reference_metadata(
    record: dict[str, Any], registration_config: dict[str, Any] | None,
) -> tuple[str | None, np.ndarray | None, tuple[float, ...] | None, Any | None, list[int] | None]:
    reference_name = _reference_modality(registration_config)
    reference_path = record["image_paths"].get(reference_name)
    if reference_path is None and record["image_paths"]:
        reference_name, reference_path = next(iter(record["image_paths"].items()))
    if reference_path is None:
        return None, None, None, None, None
    reference_array, reference_affine, reference_spacing, reference_header = load_nifti(reference_path)
    return reference_path, reference_affine, reference_spacing, reference_header, list(reference_array.shape)


def estimate_cine_reference_frame(cine_resampled: np.ndarray) -> int:
    frames = cine_resampled
    z_center = frames.shape[1] // 2
    z_radius = max(1, frames.shape[1] // 4)
    y0 = frames.shape[2] // 4
    y1 = frames.shape[2] - y0
    x0 = frames.shape[3] // 4
    x1 = frames.shape[3] - x0
    window = frames[:, max(0, z_center - z_radius):min(frames.shape[1], z_center + z_radius + 1), y0:y1, x0:x1]
    blood_scores = [float((frame > np.percentile(frame, 85.0)).sum()) for frame in window]
    return int(np.argmax(blood_scores))


def select_cine_frame_indices(
    num_frames: int,
    reference_frame_index: int,
    frame_fraction: float = 2.0 / 3.0,
    max_frames: int = 20,
) -> list[int]:
    """Select a fixed ED-anchored temporal window from a cine sequence.

    CineMyoPS-style training uses the ED/reference frame plus a contiguous
    cardiac-cycle segment. Returning a fixed-length list keeps slice batches
    stackable even when a future dataset has fewer frames than expected.
    """
    if num_frames <= 0:
        raise ValueError("Cine sequence must contain at least one frame.")
    frame_fraction = max(0.0, min(float(frame_fraction), 1.0))
    requested = int(round(num_frames * frame_fraction))
    requested = max(1, requested)
    if max_frames > 0:
        requested = min(int(max_frames), requested)
    reference_frame_index = int(reference_frame_index) % int(num_frames)
    indices = [(reference_frame_index + offset) % num_frames for offset in range(requested)]
    if max_frames > 0 and indices:
        while len(indices) < int(max_frames):
            indices.append(indices[-1])
    return [int(i) for i in indices]


def build_cine_temporal_features(cine_resampled: np.ndarray, reference_frame_index: int) -> np.ndarray:
    ref_image = cine_resampled[int(reference_frame_index)]
    temporal_mean = cine_resampled.mean(axis=0)
    temporal_std = cine_resampled.std(axis=0)
    temporal_range = cine_resampled.max(axis=0) - cine_resampled.min(axis=0)
    if cine_resampled.shape[0] > 1:
        motion_energy = np.abs(np.diff(cine_resampled, axis=0)).mean(axis=0)
    else:
        motion_energy = np.zeros_like(ref_image, dtype=np.float32)
    features = [ref_image, temporal_mean, temporal_std, temporal_range, motion_energy]
    return np.stack([robust_zscore(f).astype(np.float32) for f in features], axis=0)


def preprocess_myops_case(
    record: dict[str, Any], cache_dir: str | Path, target_spacing: list[float],
    registration_config: dict[str, Any] | None = None,
) -> Path:
    cache_destination = cache_path(cache_dir, TRACK_MYOPS, record["case_id"])
    cache_destination.parent.mkdir(parents=True, exist_ok=True)

    channels: list[np.ndarray | None] = []
    reference_path, affine, original_spacing, header, original_shape = _load_myops_reference_metadata(
        record, registration_config,
    )
    registration_qc: dict[str, Any] = {
        "enabled": _registration_enabled(registration_config),
        "reference_modality": _reference_modality(registration_config),
        "reference_path": str(reference_path) if reference_path is not None else None,
        "modalities": {},
    }
    mode = _registration_mode(registration_config)
    for modality in MYOPS_MODALITIES:
        path = record["image_paths"].get(modality)
        if path is None:
            channels.append(None)
            registration_qc["modalities"][modality] = {"status": "missing"}
            continue
        spacing = original_spacing
        if (
            _registration_enabled(registration_config)
            and reference_path is not None
            and str(path) != str(reference_path)
        ):
            try:
                array, qc = _register_to_reference(path, reference_path, mode)
                registration_qc["modalities"][modality] = qc
            except Exception as exc:
                array, _, spacing, _ = load_nifti(path)
                registration_qc["modalities"][modality] = {
                    "status": "fallback_unregistered", "mode": mode, "error": str(exc),
                }
        else:
            array, _, spacing, _ = load_nifti(path)
            registration_qc["modalities"][modality] = {
                "status": "reference" if str(path) == str(reference_path) else "unregistered",
            }
        if spacing is None:
            _, _, spacing, _ = load_nifti(path)
        array = robust_zscore(array)
        array = resample_nd(array, spacing, target_spacing, order=1)
        channels.append(_transpose_to_zhw(array).astype(np.float32))

    reference_shape = next(ch.shape for ch in channels if ch is not None)
    image = np.stack(
        [ch if ch is not None else np.zeros(reference_shape, dtype=np.float32) for ch in channels],
        axis=0,
    )

    label_path = record.get("label_path")
    label_available = bool(label_path) and Path(str(label_path)).exists()
    if label_available:
        label_array, _, label_spacing, _ = load_nifti(label_path)
        fine_label = official_to_train_labels(label_array, TRACK_MYOPS, STAGE_FINE)
        fine_label = resample_nd(fine_label, label_spacing, target_spacing, order=0).astype(np.int16)
        fine_label = _transpose_to_zhw(fine_label)
        coarse_label = official_to_train_labels(label_array, TRACK_MYOPS, STAGE_COARSE)
        coarse_label = resample_nd(coarse_label, label_spacing, target_spacing, order=0).astype(np.int16)
        coarse_label = _transpose_to_zhw(coarse_label)
    else:
        fine_label = np.zeros(reference_shape, dtype=np.int16)
        coarse_label = np.zeros(reference_shape, dtype=np.int16)

    positive_bbox = compute_bbox(fine_label > 0, margin=[1, 12, 12])
    lesion_bbox = compute_bbox(np.isin(fine_label, [4, 5]), margin=[1, 12, 12])
    coarse_bbox = compute_bbox(coarse_label > 0, margin=[1, 16, 16])

    payload = {
        "track": TRACK_MYOPS,
        "case_id": record["case_id"],
        "center": record["center"],
        "center_domain_id": int(record["center_domain_id"]),
        "image": image,
        "fine_label": fine_label,
        "coarse_label": coarse_label,
        "modality_presence_mask": list(record["modality_presence_mask"]),
        "coarse_supervision_mask": list(record["coarse_supervision_mask"]),
        "fine_supervision_mask": list(record["fine_supervision_mask"]),
        "target_spacing": list(target_spacing),
        "original_spacing": original_spacing,
        "original_shape": original_shape,
        "resampled_shape": list(fine_label.shape),
        "registration_qc": registration_qc,
        "positive_bbox": positive_bbox,
        "lesion_bbox": lesion_bbox,
        "coarse_bbox": coarse_bbox,
        "affine": affine,
        "header": header,
    }
    torch_save(payload, cache_destination)
    return cache_destination


def preprocess_cine_case(
    record: dict[str, Any], cache_dir: str | Path, target_spacing: list[float],
    temporal_config: dict[str, Any] | None = None,
) -> Path:
    cache_destination = cache_path(cache_dir, TRACK_CINE, record["case_id"])
    cache_destination.parent.mkdir(parents=True, exist_ok=True)

    cine, affine, spacing, header = load_nifti(record["image_paths"]["Cine"])
    cine = cine.astype(np.float32)
    if cine.ndim != 4:
        raise ValueError(f'Expected 4D cine for {record["case_id"]}, got {cine.shape}')

    frames = []
    for frame_idx in range(cine.shape[-1]):
        frame = robust_zscore(cine[..., frame_idx])
        frame = resample_nd(frame, spacing[:3], target_spacing, order=1)
        frames.append(_transpose_to_zhw(frame))
    cine_resampled = np.stack(frames, axis=0).astype(np.float32)
    heuristic_ref_frame = estimate_cine_reference_frame(cine_resampled)
    ref_image = cine_resampled[heuristic_ref_frame]
    cine_features = build_cine_temporal_features(cine_resampled, heuristic_ref_frame)
    temporal_enabled = bool((temporal_config or {}).get("enabled", False))

    selected_frame_indices = select_cine_frame_indices(
        num_frames=int(cine_resampled.shape[0]),
        reference_frame_index=int(heuristic_ref_frame),
        frame_fraction=float((temporal_config or {}).get("frame_fraction", (temporal_config or {}).get("cine_frame_fraction", 2.0 / 3.0))),
        max_frames=int((temporal_config or {}).get("max_frames", (temporal_config or {}).get("max_cine_frames", 20))),
    )

    label_path = record.get("label_path")
    label_available = bool(label_path) and Path(str(label_path)).exists()
    if label_available:
        label_array, _, label_spacing, _ = load_nifti(label_path)
        fine_label = official_to_train_labels(label_array, TRACK_CINE, STAGE_FINE)
        fine_label = resample_nd(fine_label, label_spacing[:3], target_spacing, order=0).astype(np.int16)
        fine_label = _transpose_to_zhw(fine_label)
        coarse_label = official_to_train_labels(label_array, TRACK_CINE, STAGE_COARSE)
        coarse_label = resample_nd(coarse_label, label_spacing[:3], target_spacing, order=0).astype(np.int16)
        coarse_label = _transpose_to_zhw(coarse_label)
        fine_supervision_mask = list(record["fine_supervision_mask"])
        coarse_supervision_mask = list(record["coarse_supervision_mask"])
    else:
        fine_label = np.zeros_like(ref_image, dtype=np.int16)
        coarse_label = np.zeros_like(ref_image, dtype=np.int16)
        fine_supervision_mask = [0.0, 0.0, 0.0]
        coarse_supervision_mask = [0.0, 0.0]
    fine_label = center_crop_or_pad(fine_label, list(ref_image.shape), pad_value=0).astype(np.int16)
    coarse_label = center_crop_or_pad(coarse_label, list(ref_image.shape), pad_value=0).astype(np.int16)

    positive_bbox = compute_bbox(fine_label > 0, margin=[1, 12, 12])
    lesion_bbox = compute_bbox(fine_label == 3, margin=[1, 12, 12])
    coarse_bbox = compute_bbox(coarse_label > 0, margin=[1, 16, 16])

    payload = {
        "track": TRACK_CINE,
        "case_id": record["case_id"],
        "center": record["center"],
        "center_domain_id": int(record["center_domain_id"]),
        "cine": cine_resampled,
        "ref_image": ref_image,
        "cine_features": cine_features if temporal_enabled else ref_image[None],
        "cine_temporal_features_enabled": temporal_enabled,
        "reference_frame_index": int(heuristic_ref_frame),
        "selected_frame_indices": selected_frame_indices,
        "cine_frame_fraction": float((temporal_config or {}).get("frame_fraction", (temporal_config or {}).get("cine_frame_fraction", 2.0 / 3.0))),
        "max_cine_frames": int((temporal_config or {}).get("max_frames", (temporal_config or {}).get("max_cine_frames", 20))),
        "fine_label": fine_label,
        "coarse_label": coarse_label,
        "modality_presence_mask": list(record["modality_presence_mask"]),
        "coarse_supervision_mask": coarse_supervision_mask,
        "fine_supervision_mask": fine_supervision_mask,
        "target_spacing": list(target_spacing),
        "original_spacing": list(spacing),
        "original_shape": list(cine.shape),
        "resampled_shape": list(fine_label.shape),
        "positive_bbox": positive_bbox,
        "lesion_bbox": lesion_bbox,
        "coarse_bbox": coarse_bbox,
        "affine": affine,
        "header": header,
    }
    torch_save(payload, cache_destination)
    return cache_destination


def preprocess_record(
    record: dict[str, Any], cache_dir: str | Path,
    myops_target_spacing: list[float], cine_target_spacing: list[float],
    registration_config: dict[str, Any] | None = None,
    cine_temporal_config: dict[str, Any] | None = None,
) -> Path:
    if record["track"] == TRACK_MYOPS:
        return preprocess_myops_case(record, cache_dir, myops_target_spacing, registration_config=registration_config)
    if record["track"] == TRACK_CINE:
        return preprocess_cine_case(record, cache_dir, cine_target_spacing, temporal_config=cine_temporal_config)
    raise ValueError(f'Unknown track: {record["track"]}')
