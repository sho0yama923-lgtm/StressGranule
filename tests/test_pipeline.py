from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import io

import stress_granule.pipeline as pipeline
from stress_granule.cellpose_masks import MaskGenerationResult


def test_detect_spots_log_finds_masked_intracellular_spots_and_writes_outputs(tmp_path: Path) -> None:
    image, mask = _make_test_image_and_mask()
    image_path = tmp_path / "synthetic.tif"
    mask_path = tmp_path / "synthetic_mask.tif"
    csv_path = tmp_path / "spots.csv"
    overlay_path = tmp_path / "overlay.png"
    io.imsave(image_path, image, check_contrast=False)
    io.imsave(mask_path, mask, check_contrast=False)

    result = pipeline.detect_spots_log(
        image_path=image_path,
        mask_path=mask_path,
        output_csv=csv_path,
        output_overlay=overlay_path,
        top_hat_radius=10,
        min_sigma=1.0,
        max_sigma=3.5,
        num_sigma=10,
        threshold_rel=0.12,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        local_contrast_ratio=0.01,
        local_min_intensity=0.0005,
        edge_ratio=0.35,
    )

    assert result.spot_count >= 2
    assert result.mask_path == mask_path
    assert result.screened_cell_ids == (1,)
    assert csv_path.exists()
    assert overlay_path.exists()
    assert list(result.spots.columns) == ["y", "x", "sigma", "radius", "intensity"]


def test_detect_spots_log_reads_cached_mask_from_project_masks_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image, mask = _make_test_image_and_mask()
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)
    image_path = tmp_path / "auto.tif"
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask_path = mask_dir / "auto_mask.tif"
    io.imsave(image_path, image, check_contrast=False)
    io.imsave(mask_path, mask, check_contrast=False)

    result = pipeline.detect_spots_log(
        image_path=image_path,
        output_csv=tmp_path / "auto.csv",
        output_overlay=tmp_path / "auto.png",
        top_hat_radius=10,
        min_sigma=1.0,
        max_sigma=3.5,
        num_sigma=10,
        threshold_rel=0.12,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        local_contrast_ratio=0.01,
        local_min_intensity=0.0005,
        edge_ratio=0.35,
    )

    assert result.mask_path == mask_path
    assert result.spot_count >= 2


def test_detect_spots_log_generates_missing_mask_in_project_masks_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image, mask = _make_test_image_and_mask()
    image_path = tmp_path / "generated.tif"
    io.imsave(image_path, image, check_contrast=False)
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", tmp_path)

    def fake_generate_cell_masks(
        image_paths,
        *,
        output_dir,
        use_gpu,
        model_type,
        downsample_factor,
        diameter_original,
        cellprob_threshold,
        channels,
        model=None,
        runner=None,
    ):
        assert list(image_paths) == [image_path]
        assert output_dir == tmp_path / "masks"
        assert use_gpu is False
        assert model_type == "cyto2"
        assert downsample_factor == 4
        assert diameter_original == 400.0
        assert cellprob_threshold == -2.0
        assert channels == (0, 0)

        output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = output_dir / "generated_mask.tif"
        io.imsave(mask_path, mask, check_contrast=False)
        return [MaskGenerationResult(image_path=image_path, mask_path=mask_path, mask=mask)]

    monkeypatch.setattr(pipeline, "generate_cell_masks", fake_generate_cell_masks)

    result = pipeline.detect_spots_log(
        image_path=image_path,
        output_csv=tmp_path / "generated.csv",
        output_overlay=tmp_path / "generated.png",
        top_hat_radius=10,
        min_sigma=1.0,
        max_sigma=3.5,
        num_sigma=10,
        threshold_rel=0.12,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        local_contrast_ratio=0.01,
        local_min_intensity=0.0005,
        edge_ratio=0.35,
    )

    assert result.mask_path == tmp_path / "masks" / "generated_mask.tif"
    assert result.spot_count >= 2


def test_detect_spots_log_suppresses_negative_control_with_mask(tmp_path: Path) -> None:
    image, mask = _make_negative_image_and_mask()
    image_path = tmp_path / "negative.tif"
    mask_path = tmp_path / "negative_mask.tif"
    io.imsave(image_path, image, check_contrast=False)
    io.imsave(mask_path, mask, check_contrast=False)

    result = pipeline.detect_spots_log(
        image_path=image_path,
        mask_path=mask_path,
        output_csv=tmp_path / "negative.csv",
        output_overlay=tmp_path / "negative.png",
        top_hat_radius=10,
        min_sigma=1.0,
        max_sigma=3.5,
        num_sigma=10,
        threshold_rel=0.12,
        screen_min_area=200,
        screen_min_max_intensity=0.0005,
        kurtosis_threshold=0.0,
        skewness_threshold=0.0,
        local_contrast_ratio=0.03,
        local_min_intensity=0.001,
        edge_ratio=0.2,
    )

    assert result.spot_count == 0


def test_detect_spots_log_rejects_non_2d_image(tmp_path: Path) -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image_path = tmp_path / "rgb.tif"
    io.imsave(image_path, image, check_contrast=False)

    try:
        pipeline.detect_spots_log(image_path=image_path)
    except ValueError as exc:
        assert "2D grayscale" in str(exc)
    else:
        raise AssertionError("ValueError was not raised for RGB TIFF input")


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
