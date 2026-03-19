from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import io

from stress_granule.pipeline_hmaxima import detect_spots_hmaxima


def test_detect_spots_hmaxima_finds_masked_intracellular_spots(tmp_path: Path) -> None:
    image, mask = _make_test_image_and_mask()
    image_path = tmp_path / "synthetic.tif"
    mask_path = tmp_path / "synthetic_mask.tif"
    csv_path = tmp_path / "spots.csv"
    overlay_path = tmp_path / "overlay.png"
    io.imsave(image_path, image, check_contrast=False)
    io.imsave(mask_path, mask, check_contrast=False)

    result = detect_spots_hmaxima(
        image_path=image_path,
        mask_path=mask_path,
        output_csv=csv_path,
        output_overlay=overlay_path,
        top_hat_radius=10,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        h_maxima_h=0.0002,
        min_distance=2.0,
        smoothing_sigma=0.0,
        local_contrast_ratio=0.01,
        local_min_intensity=0.0005,
        edge_ratio=0.35,
    )

    assert result.spot_count >= 2
    assert result.mask_path == mask_path
    assert csv_path.exists()
    assert overlay_path.exists()


def test_detect_spots_hmaxima_suppresses_negative_control(tmp_path: Path) -> None:
    image, mask = _make_negative_image_and_mask()
    image_path = tmp_path / "negative.tif"
    mask_path = tmp_path / "negative_mask.tif"
    io.imsave(image_path, image, check_contrast=False)
    io.imsave(mask_path, mask, check_contrast=False)

    result = detect_spots_hmaxima(
        image_path=image_path,
        mask_path=mask_path,
        output_csv=tmp_path / "negative.csv",
        output_overlay=tmp_path / "negative.png",
        top_hat_radius=10,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        h_maxima_h=0.01,
        min_distance=3.0,
        local_contrast_ratio=0.03,
        local_min_intensity=0.001,
        edge_ratio=0.2,
    )

    assert result.spot_count == 0


def _make_test_image_and_mask(shape: tuple[int, int] = (128, 128)) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.full(shape, 18.0, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint16)

    cell = ((yy - 64) ** 2) / (36**2) + ((xx - 64) ** 2) / (30**2) <= 1.0
    mask[cell] = 1
    image[cell] += 24.0
    image += (xx / shape[1]) * 5.0
    image += (yy / shape[0]) * 3.0

    for center_y, center_x, amplitude, sigma in [
        (50.0, 58.0, 55.0, 2.2),
        (79.0, 75.0, 48.0, 2.0),
    ]:
        image += amplitude * np.exp(
            -(((yy - center_y) ** 2) + ((xx - center_x) ** 2)) / (2.0 * sigma**2)
        ).astype(np.float32)

    rng = np.random.default_rng(0)
    image += rng.normal(0.0, 1.2, size=shape).astype(np.float32)
    return np.clip(image, 0, 65535).astype(np.uint16), mask


def _make_negative_image_and_mask(shape: tuple[int, int] = (128, 128)) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.full(shape, 18.0, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint16)

    cell = ((yy - 64) ** 2) / (36**2) + ((xx - 64) ** 2) / (30**2) <= 1.0
    mask[cell] = 1
    image[cell] += 24.0
    image += (xx / shape[1]) * 5.0
    image += (yy / shape[0]) * 3.0

    rng = np.random.default_rng(1)
    image += rng.normal(0.0, 1.2, size=shape).astype(np.float32)
    return np.clip(image, 0, 65535).astype(np.uint16), mask
