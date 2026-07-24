import numpy as np
from scipy.ndimage import zoom, gaussian_filter, map_coordinates


def random_sized_crop(image_channels, label, dim, rng):
    """Random scale (0.9-1.1) + crop + resize to dim x dim.

    image_channels: list of [H, W] arrays (all modalities + mask)
    label: [H, W] integer array
    """
    h, w = image_channels[0].shape
    scale = rng.uniform(0.9, 1.1)
    crop_size = int(dim * scale)
    crop_size = min(crop_size, min(h, w))

    h_off = rng.integers(0, max(1, h - crop_size + 1))
    w_off = rng.integers(0, max(1, w - crop_size + 1))

    cropped_imgs = []
    for img in image_channels:
        patch = img[h_off:h_off + crop_size, w_off:w_off + crop_size]
        if patch.shape[0] != dim or patch.shape[1] != dim:
            zy = dim / patch.shape[0]
            zx = dim / patch.shape[1]
            patch = zoom(patch, (zy, zx), order=1)
        cropped_imgs.append(patch)

    lab_patch = label[h_off:h_off + crop_size, w_off:w_off + crop_size]
    if lab_patch.shape[0] != dim or lab_patch.shape[1] != dim:
        zy = dim / lab_patch.shape[0]
        zx = dim / lab_patch.shape[1]
        lab_patch = zoom(lab_patch, (zy, zx), order=0)

    return cropped_imgs, lab_patch


def center_crop(image_channels, label, dim):
    """Center crop to dim x dim."""
    h, w = image_channels[0].shape
    h_start = max(0, (h - dim) // 2)
    w_start = max(0, (w - dim) // 2)
    h_end = h_start + dim
    w_end = w_start + dim

    cropped_imgs = []
    for img in image_channels:
        patch = np.zeros((dim, dim), dtype=img.dtype)
        src_h = min(dim, h)
        src_w = min(dim, w)
        patch[:src_h, :src_w] = img[h_start:h_start + src_h, w_start:w_start + src_w]
        cropped_imgs.append(patch)

    lab_patch = np.zeros((dim, dim), dtype=label.dtype)
    src_h = min(dim, h)
    src_w = min(dim, w)
    lab_patch[:src_h, :src_w] = label[h_start:h_start + src_h, w_start:w_start + src_w]

    return cropped_imgs, lab_patch


def _elastic_deform(channels, label, rng, alpha=150.0, sigma=8.0):
    h, w = label.shape
    dx = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma) * alpha
    dy = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma) * alpha
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    coords = [y + dy, x + dx]
    out = [map_coordinates(ch, coords, order=1, mode="reflect").astype(np.float32) for ch in channels]
    lab = map_coordinates(label, coords, order=0, mode="constant", cval=0)
    return out, lab


def augment(image_channels, label, rng, dim=192, n_intensity_ch=None):
    """Training augmentation: RandomSizedCrop + flip + rotation + elastic + gamma + noise."""
    image_channels, label = random_sized_crop(image_channels, label, dim, rng)

    if rng.random() < 0.5:
        image_channels = [np.flip(img, axis=1).copy() for img in image_channels]
        label = np.flip(label, axis=1).copy()

    if rng.random() < 0.5:
        image_channels = [np.flip(img, axis=0).copy() for img in image_channels]
        label = np.flip(label, axis=0).copy()

    k = rng.integers(0, 4)
    if k > 0:
        image_channels = [np.rot90(img, k=k).copy() for img in image_channels]
        label = np.rot90(label, k=k).copy()

    if rng.random() < 0.3:
        alpha = rng.uniform(80.0, 200.0)
        sigma = rng.uniform(6.0, 10.0)
        image_channels, label = _elastic_deform(image_channels, label, rng, alpha, sigma)

    if n_intensity_ch is None:
        n_intensity_ch = len(image_channels) - 1
    if rng.random() < 0.5:
        gamma = rng.uniform(0.6, 1.6)
        for i in range(n_intensity_ch):
            ch = image_channels[i]
            mn, mx = ch.min(), ch.max()
            if mx - mn > 1e-8:
                ch_norm = (ch - mn) / (mx - mn)
                image_channels[i] = (np.power(ch_norm, gamma) * (mx - mn) + mn).astype(np.float32)

    if rng.random() < 0.4:
        noise_sigma = rng.uniform(0.01, 0.06)
        for i in range(n_intensity_ch):
            image_channels[i] = (image_channels[i] + rng.normal(0, noise_sigma, size=image_channels[i].shape)).astype(np.float32)

    return image_channels, label
