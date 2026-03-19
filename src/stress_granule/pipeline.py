from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.stats import kurtosis, skew
from skimage import exposure, filters, io, measure, morphology, transform, util
from skimage.feature import blob_log

from .cellpose_masks import generate_cell_masks


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 検出感度を調整するときは、まずここを編集します。
# ここで定義した値は Python API と CLI の両方で共通して使われます。
# min_sigma: 検出する最小スケール。小さいほど小さく淡い輝点を拾いやすくなります。
# max_sigma: 検出する最大スケール。大きいほど大きな顆粒を拾いやすくなります。
# threshold_rel: LoG 応答の閾値。小さいほど検出感度が上がります。
# overlap: 近接した候補を別々に残す度合い。大きいほど近い輝点を分けて残しやすくなります。
# local_contrast_ratio: 後段フィルタで使う spot/background 比の下限。小さいほど弱い輝点を残しやすくなります。
# local_min_intensity: 後段フィルタで使う top-hat 強度の下限。小さいほど暗い輝点を残しやすくなります。
# edge_ratio: エッジ除去フィルタの強さ。大きいほどエッジ近傍の候補を残しやすくなります。
DEFAULT_MIN_SIGMA = 0.75
DEFAULT_MAX_SIGMA = 5
DEFAULT_NUM_SIGMA = 15
DEFAULT_THRESHOLD_REL = 0.0005
DEFAULT_OVERLAP = 0.50
DEFAULT_LOCAL_CONTRAST_RATIO = 0.00
DEFAULT_LOCAL_MIN_INTENSITY = 0.0000
DEFAULT_EDGE_RATIO = 0.8


@dataclass(slots=True)
class DetectionResult:
    image_path: Path
    mask_path: Path | None
    image: np.ndarray
    cell_labels: np.ndarray
    top_hat_image: np.ndarray
    opened_image: np.ndarray
    screened_cell_ids: tuple[int, ...]
    detection_threshold: float
    spots: pd.DataFrame
    overlay_figure: plt.Figure

    @property
    def cell_mask(self) -> np.ndarray:
        return self.cell_labels > 0

    @property
    def spot_count(self) -> int:
        return int(len(self.spots))


def detect_spots_log(
    image_path,
    output_csv="spots.csv",
    output_overlay="overlay.png",
    mask_path=None,
    use_cellpose=False,
    cellpose_gpu=False,
    cellpose_model_type="cyto2",
    cellpose_diameter=100.0,
    cellpose_channels=(0, 0),
    cellprob_threshold=-2.0,
    downsample_factor=4,
    bg_sigma=20,
    min_sigma=DEFAULT_MIN_SIGMA,
    max_sigma=DEFAULT_MAX_SIGMA,
    num_sigma=DEFAULT_NUM_SIGMA,
    threshold_rel=DEFAULT_THRESHOLD_REL,
    overlap=DEFAULT_OVERLAP,
    top_hat_radius=None,
    screen_min_area=100,
    screen_min_max_intensity=0.003,
    kurtosis_threshold=5.0,
    skewness_threshold=1.5,
    local_contrast_ratio=DEFAULT_LOCAL_CONTRAST_RATIO,
    local_min_intensity=DEFAULT_LOCAL_MIN_INTENSITY,
    edge_ratio=DEFAULT_EDGE_RATIO,
    linear_max_distance=20.0,
    linear_angle_tolerance_deg=15.0,
):
    image_path = Path(image_path)
    output_csv = Path(output_csv)
    output_overlay = Path(output_overlay)

    applied_top_hat_radius = int(top_hat_radius or max(3, round(float(bg_sigma))))

    image, cell_labels, loaded_mask_path = _prepare_image_and_labels(
        image_path=image_path,
        mask_path=mask_path,
        use_cellpose=use_cellpose,
        cellpose_gpu=cellpose_gpu,
        cellpose_model_type=cellpose_model_type,
        cellpose_diameter=cellpose_diameter,
        cellpose_channels=cellpose_channels,
        cellprob_threshold=cellprob_threshold,
        downsample_factor=downsample_factor,
    )

    top_hat_image, opened_image = correct_uneven_illumination(
        image,
        disk_radius=applied_top_hat_radius,
    )
    screened_cell_ids = screen_cells_for_granules(
        img_tophat=top_hat_image,
        cell_labels=cell_labels,
        min_area=screen_min_area,
        min_max_intensity=screen_min_max_intensity,
        kurtosis_threshold=kurtosis_threshold,
        skewness_threshold=skewness_threshold,
    )
    target_image = _build_target_image(top_hat_image, cell_labels, screened_cell_ids)
    blobs = detect_granules_log(
        target_image,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    blobs = filter_by_local_contrast(
        blobs,
        img_tophat=top_hat_image,
        img_opened=opened_image,
        contrast_ratio=local_contrast_ratio,
        min_intensity=local_min_intensity,
    )
    blobs = filter_by_edge(blobs, img_opened=opened_image, edge_ratio=edge_ratio)
    blobs = filter_collinear_blobs(
        blobs,
        max_distance=linear_max_distance,
        angle_tolerance_deg=linear_angle_tolerance_deg,
    )
    spots = _blobs_to_dataframe(blobs, image)

    _save_spots_csv(spots, output_csv)
    figure = _create_overlay_figure(
        image=image,
        cell_labels=cell_labels,
        screened_cell_ids=screened_cell_ids,
        spots=spots,
        title=image_path.name,
    )
    _save_overlay_figure(figure, output_overlay)
    plt.close(figure)

    return DetectionResult(
        image_path=image_path,
        mask_path=loaded_mask_path,
        image=image,
        cell_labels=cell_labels,
        top_hat_image=top_hat_image,
        opened_image=opened_image,
        screened_cell_ids=screened_cell_ids,
        detection_threshold=float(threshold_rel),
        spots=spots,
        overlay_figure=figure,
    )


def _prepare_image_and_labels(
    *,
    image_path: Path,
    mask_path: Path | None,
    use_cellpose: bool,
    cellpose_gpu: bool,
    cellpose_model_type: str,
    cellpose_diameter: float,
    cellpose_channels: tuple[int, int],
    cellprob_threshold: float,
    downsample_factor: int | None,
) -> tuple[np.ndarray, np.ndarray, Path | None]:
    image = _load_grayscale_tiff(image_path)
    resolved_mask_path = _resolve_or_create_mask_path(
        image_path=image_path,
        mask_path=mask_path,
        force_cellpose=use_cellpose,
        cellpose_gpu=cellpose_gpu,
        cellpose_model_type=cellpose_model_type,
        cellpose_diameter=cellpose_diameter,
        cellpose_channels=cellpose_channels,
        cellprob_threshold=cellprob_threshold,
        downsample_factor=downsample_factor,
    )

    if resolved_mask_path is not None:
        cell_labels = _load_label_mask(resolved_mask_path)
        image = _align_image_to_mask(image, cell_labels, downsample_factor)
        return image, cell_labels, resolved_mask_path

    raise RuntimeError("A Cellpose mask could not be resolved or generated.")


def _resolve_or_create_mask_path(
    *,
    image_path: Path,
    mask_path: str | Path | None,
    force_cellpose: bool,
    cellpose_gpu: bool,
    cellpose_model_type: str,
    cellpose_diameter: float,
    cellpose_channels: tuple[int, int],
    cellprob_threshold: float,
    downsample_factor: int | None,
) -> Path | None:
    if mask_path is not None:
        resolved = Path(mask_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Mask file was not found: {resolved}")
        return resolved

    masks_dir = PROJECT_ROOT / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    canonical_mask_path = masks_dir / f"{image_path.stem}_mask.tif"
    legacy_mask_path = masks_dir / f"{image_path.stem}_mask.tiff"

    if not force_cellpose:
        for candidate in (canonical_mask_path, legacy_mask_path):
            if candidate.exists():
                return candidate

    applied_downsample = int(downsample_factor or 4)
    diameter_original = float(cellpose_diameter) * float(applied_downsample)
    results = generate_cell_masks(
        [image_path],
        output_dir=masks_dir,
        use_gpu=cellpose_gpu,
        model_type=cellpose_model_type,
        downsample_factor=applied_downsample,
        diameter_original=diameter_original,
        cellprob_threshold=cellprob_threshold,
        channels=cellpose_channels,
    )
    if not results:
        raise ValueError(f"Cellpose mask generation returned no results for: {image_path}")
    return results[0].mask_path


def _load_grayscale_tiff(image_path: Path) -> np.ndarray:
    if image_path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Only tif / tiff images are supported.")
    if not image_path.exists():
        raise FileNotFoundError(str(image_path))

    image = io.imread(image_path)
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale TIFF image. shape={array.shape}")
    return util.img_as_float32(array)


def _load_label_mask(mask_path: Path) -> np.ndarray:
    mask = io.imread(mask_path)
    array = np.asarray(mask)
    while array.ndim > 2:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D label mask. shape={array.shape}")

    if np.issubdtype(array.dtype, np.bool_) or int(array.max()) <= 1:
        labels = measure.label(array > 0)
    else:
        labels = array.astype(np.uint16, copy=False)
    return labels


def _align_image_to_mask(
    image: np.ndarray,
    cell_labels: np.ndarray,
    downsample_factor: int | None,
) -> np.ndarray:
    if image.shape == cell_labels.shape:
        return image

    if downsample_factor not in (None, 1):
        reduced = _downsample_image(image, int(downsample_factor))
        if reduced.shape == cell_labels.shape:
            return reduced

    inferred = _infer_downsample_factor(image.shape, cell_labels.shape)
    if inferred is not None:
        return _downsample_image(image, inferred)

    resized = transform.resize(
        image,
        cell_labels.shape,
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    return resized.astype(np.float32, copy=False)


def _infer_downsample_factor(image_shape: tuple[int, int], mask_shape: tuple[int, int]) -> int | None:
    if image_shape[0] % mask_shape[0] != 0 or image_shape[1] % mask_shape[1] != 0:
        return None
    row_factor = image_shape[0] // mask_shape[0]
    col_factor = image_shape[1] // mask_shape[1]
    if row_factor == col_factor and row_factor > 1:
        return int(row_factor)
    return None


def _downsample_image(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return image.astype(np.float32, copy=False)
    reduced = transform.downscale_local_mean(image, (factor, factor))
    return reduced.astype(np.float32, copy=False)


def correct_uneven_illumination(
    image: np.ndarray,
    *,
    disk_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    image_float = util.img_as_float32(image)
    opened = morphology.opening(image_float, morphology.disk(disk_radius))
    top_hat = np.clip(image_float - opened, 0.0, None)
    return top_hat.astype(np.float32, copy=False), opened.astype(np.float32, copy=False)


def screen_cells_for_granules(
    *,
    img_tophat: np.ndarray,
    cell_labels: np.ndarray,
    min_area: int,
    min_max_intensity: float,
    kurtosis_threshold: float,
    skewness_threshold: float,
) -> tuple[int, ...]:
    passing_ids: list[int] = []

    for prop in measure.regionprops(cell_labels, intensity_image=img_tophat):
        if prop.area < int(min_area):
            continue

        pixels = img_tophat[cell_labels == prop.label]
        if pixels.size < 8:
            continue
        if float(pixels.max()) < float(min_max_intensity):
            continue

        kurt = float(kurtosis(pixels, fisher=True, bias=False))
        sk = float(skew(pixels, bias=False))
        if not np.isfinite(kurt) or not np.isfinite(sk):
            continue
        if kurt < float(kurtosis_threshold):
            continue
        if sk < float(skewness_threshold):
            continue

        passing_ids.append(int(prop.label))

    return tuple(passing_ids)


def _build_target_image(
    top_hat_image: np.ndarray,
    cell_labels: np.ndarray,
    screened_cell_ids: tuple[int, ...],
) -> np.ndarray:
    if not screened_cell_ids:
        return np.zeros_like(top_hat_image, dtype=np.float32)

    screened_mask = np.isin(cell_labels, screened_cell_ids)
    masked_values = top_hat_image[screened_mask]
    target = np.zeros_like(top_hat_image, dtype=np.float32)
    target[screened_mask] = exposure.rescale_intensity(masked_values, out_range=(0.0, 1.0))
    return target


def detect_granules_log(
    image: np.ndarray,
    *,
    min_sigma: float,
    max_sigma: float,
    num_sigma: int,
    threshold_rel: float,
    overlap: float,
) -> np.ndarray:
    blobs = blob_log(
        image,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=num_sigma,
        threshold_rel=threshold_rel,
        overlap=overlap,
    )
    if blobs.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    blobs = blobs.astype(np.float32, copy=False)
    blobs[:, 2] *= np.sqrt(2.0)
    return blobs


def filter_by_local_contrast(
    blobs: np.ndarray,
    *,
    img_tophat: np.ndarray,
    img_opened: np.ndarray,
    contrast_ratio: float,
    min_intensity: float,
) -> np.ndarray:
    if blobs.size == 0:
        return blobs

    height, width = img_tophat.shape
    keep: list[np.ndarray] = []
    for blob in blobs:
        iy = int(np.clip(round(float(blob[0])), 0, height - 1))
        ix = int(np.clip(round(float(blob[1])), 0, width - 1))
        tophat_value = float(img_tophat[iy, ix])
        opened_value = float(img_opened[iy, ix])
        if tophat_value < float(min_intensity):
            continue
        if opened_value > 0 and tophat_value < float(contrast_ratio) * opened_value:
            continue
        keep.append(blob)

    if not keep:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(keep, dtype=np.float32)


def filter_by_edge(
    blobs: np.ndarray,
    *,
    img_opened: np.ndarray,
    edge_ratio: float,
) -> np.ndarray:
    if blobs.size == 0:
        return blobs

    edge_map = filters.sobel(img_opened)
    threshold = float(edge_map.max()) * float(edge_ratio)
    height, width = edge_map.shape
    keep: list[np.ndarray] = []
    for blob in blobs:
        iy = int(np.clip(round(float(blob[0])), 0, height - 1))
        ix = int(np.clip(round(float(blob[1])), 0, width - 1))
        if float(edge_map[iy, ix]) < threshold:
            keep.append(blob)

    if not keep:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(keep, dtype=np.float32)


def filter_collinear_blobs(
    blobs: np.ndarray,
    *,
    max_distance: float,
    angle_tolerance_deg: float,
) -> np.ndarray:
    if len(blobs) < 3:
        return blobs

    positions = blobs[:, :2]
    flagged = np.zeros(len(blobs), dtype=bool)
    tolerance_cos = np.cos(np.radians(180.0 - float(angle_tolerance_deg)))

    for idx in range(len(blobs)):
        distances = np.linalg.norm(positions - positions[idx], axis=1)
        neighbors = np.where((distances > 0) & (distances <= float(max_distance)))[0]
        if len(neighbors) < 2:
            continue

        for offset, first in enumerate(neighbors[:-1]):
            vector_first = positions[first] - positions[idx]
            norm_first = float(np.linalg.norm(vector_first))
            if norm_first <= 1e-6:
                continue
            for second in neighbors[offset + 1 :]:
                vector_second = positions[second] - positions[idx]
                norm_second = float(np.linalg.norm(vector_second))
                if norm_second <= 1e-6:
                    continue
                cos_angle = float(np.dot(vector_first, vector_second) / (norm_first * norm_second))
                if cos_angle < tolerance_cos:
                    flagged[idx] = True
                    break
            if flagged[idx]:
                break

    kept = blobs[~flagged]
    if kept.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return kept.astype(np.float32, copy=False)


def _blobs_to_dataframe(blobs: np.ndarray, image: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    height, width = image.shape
    for y, x, radius in blobs:
        iy = int(np.clip(round(float(y)), 0, height - 1))
        ix = int(np.clip(round(float(x)), 0, width - 1))
        rows.append(
            {
                "y": float(y),
                "x": float(x),
                "sigma": float(radius / np.sqrt(2.0)),
                "radius": float(radius),
                "intensity": float(image[iy, ix]),
            }
        )
    return pd.DataFrame(rows, columns=["y", "x", "sigma", "radius", "intensity"])


def _save_spots_csv(spots: pd.DataFrame, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    spots.to_csv(output_csv, index=False)


def _create_overlay_figure(
    *,
    image: np.ndarray,
    cell_labels: np.ndarray,
    screened_cell_ids: tuple[int, ...],
    spots: pd.DataFrame,
    title: str,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"{title} | original")
    axes[0].set_axis_off()

    axes[1].imshow(image, cmap="gray")
    _draw_overlay_contents(
        ax=axes[1],
        cell_labels=cell_labels,
        screened_cell_ids=screened_cell_ids,
        spots=spots,
    )
    axes[1].set_title(f"{title} | overlay | spots={len(spots)}")
    axes[1].set_axis_off()

    fig.tight_layout()
    return fig


def _draw_overlay_contents(
    *,
    ax: plt.Axes,
    cell_labels: np.ndarray,
    screened_cell_ids: tuple[int, ...],
    spots: pd.DataFrame,
) -> None:
    screened_set = set(screened_cell_ids)
    for cell_id in np.unique(cell_labels):
        if int(cell_id) == 0:
            continue
        color = "lime" if int(cell_id) in screened_set else "orange"
        ax.contour((cell_labels == cell_id).astype(np.uint8), levels=[0.5], colors=[color], linewidths=0.8)

    for row in spots.itertuples(index=False):
        circle = Circle((row.x, row.y), row.radius, fill=False, edgecolor="red", linewidth=1.4)
        ax.add_patch(circle)


def _save_overlay_figure(figure: plt.Figure, output_overlay: Path) -> None:
    output_overlay.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_overlay, dpi=200, bbox_inches="tight", pad_inches=0.05)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stress granule segmentation based on sg.py-style top-hat + LoG.")
    parser.add_argument("image_path", help="Path to the input TIFF image.")
    parser.add_argument("--output-csv", default="spots.csv", help="Path to the output CSV file.")
    parser.add_argument("--output-overlay", default="overlay.png", help="Path to the output overlay image.")
    parser.add_argument("--mask-path", default=None, help="Optional label mask TIFF path.")
    parser.add_argument(
        "--use-cellpose",
        action="store_true",
        default=False,
        help="Regenerate the cached mask in masks/ with Cellpose even if it already exists.",
    )
    parser.add_argument("--cellpose-gpu", action="store_true", default=False)
    parser.add_argument("--cellpose-model-type", default="cyto2")
    parser.add_argument(
        "--cellpose-diameter",
        type=float,
        default=100.0,
        help="Expected cell diameter on the downsampled image passed to Cellpose.",
    )
    parser.add_argument("--cellprob-threshold", type=float, default=-2.0)
    parser.add_argument("--downsample-factor", type=int, default=4)
    parser.add_argument("--bg-sigma", type=float, default=20.0)
    parser.add_argument("--top-hat-radius", type=int, default=None)
    parser.add_argument("--min-sigma", type=float, default=DEFAULT_MIN_SIGMA)
    parser.add_argument("--max-sigma", type=float, default=DEFAULT_MAX_SIGMA)
    parser.add_argument("--num-sigma", type=int, default=DEFAULT_NUM_SIGMA)
    parser.add_argument("--threshold-rel", type=float, default=DEFAULT_THRESHOLD_REL)
    parser.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
    parser.add_argument("--screen-min-area", type=int, default=100)
    parser.add_argument("--screen-min-max-intensity", type=float, default=0.003)
    parser.add_argument("--kurtosis-threshold", type=float, default=5.0)
    parser.add_argument("--skewness-threshold", type=float, default=1.5)
    parser.add_argument("--local-contrast-ratio", type=float, default=DEFAULT_LOCAL_CONTRAST_RATIO)
    parser.add_argument("--local-min-intensity", type=float, default=DEFAULT_LOCAL_MIN_INTENSITY)
    parser.add_argument("--edge-ratio", type=float, default=DEFAULT_EDGE_RATIO)
    parser.add_argument("--linear-max-distance", type=float, default=20.0)
    parser.add_argument("--linear-angle-tolerance-deg", type=float, default=15.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        result = detect_spots_log(
            image_path=args.image_path,
            output_csv=args.output_csv,
            output_overlay=args.output_overlay,
            mask_path=args.mask_path,
            use_cellpose=args.use_cellpose,
            cellpose_gpu=args.cellpose_gpu,
            cellpose_model_type=args.cellpose_model_type,
            cellpose_diameter=args.cellpose_diameter,
            cellprob_threshold=args.cellprob_threshold,
            downsample_factor=args.downsample_factor,
            bg_sigma=args.bg_sigma,
            min_sigma=args.min_sigma,
            max_sigma=args.max_sigma,
            num_sigma=args.num_sigma,
            threshold_rel=args.threshold_rel,
            overlap=args.overlap,
            top_hat_radius=args.top_hat_radius,
            screen_min_area=args.screen_min_area,
            screen_min_max_intensity=args.screen_min_max_intensity,
            kurtosis_threshold=args.kurtosis_threshold,
            skewness_threshold=args.skewness_threshold,
            local_contrast_ratio=args.local_contrast_ratio,
            local_min_intensity=args.local_min_intensity,
            edge_ratio=args.edge_ratio,
            linear_max_distance=args.linear_max_distance,
            linear_angle_tolerance_deg=args.linear_angle_tolerance_deg,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Detected spots: {result.spot_count}")
    if result.mask_path is not None:
        print(f"Mask: {result.mask_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
