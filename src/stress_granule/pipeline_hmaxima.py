from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from skimage import filters, measure, morphology

from .cli import collect_sample_paths, prompt_for_selection, resolve_image_path
from .pipeline import (
    DetectionResult,
    PROJECT_ROOT,
    _blobs_to_dataframe,
    _create_overlay_figure,
    _prepare_image_and_labels,
    _save_overlay_figure,
    _save_spots_csv,
    correct_uneven_illumination,
    filter_by_edge,
    filter_by_local_contrast,
    filter_collinear_blobs,
    screen_cells_for_granules,
)


DEFAULT_H_MAXIMA_H = 0.01
DEFAULT_MIN_DISTANCE = 6.0
DEFAULT_SPOT_RADIUS = 2.0
DEFAULT_SMOOTHING_SIGMA = 1.0


def detect_spots_hmaxima(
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
    top_hat_radius=None,
    screen_min_area=100,
    screen_min_max_intensity=0.003,
    kurtosis_threshold=5.0,
    skewness_threshold=1.5,
    h_maxima_h=DEFAULT_H_MAXIMA_H,
    min_distance=DEFAULT_MIN_DISTANCE,
    spot_radius=DEFAULT_SPOT_RADIUS,
    smoothing_sigma=DEFAULT_SMOOTHING_SIGMA,
    local_contrast_ratio=0.04,
    local_min_intensity=0.001,
    edge_ratio=0.45,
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

    top_hat_image, opened_image = correct_uneven_illumination(image, disk_radius=applied_top_hat_radius)
    screened_cell_ids = screen_cells_for_granules(
        img_tophat=top_hat_image,
        cell_labels=cell_labels,
        min_area=screen_min_area,
        min_max_intensity=screen_min_max_intensity,
        kurtosis_threshold=kurtosis_threshold,
        skewness_threshold=skewness_threshold,
    )
    screened_mask = np.isin(cell_labels, screened_cell_ids)
    target_image = np.where(screened_mask, top_hat_image, 0.0).astype(np.float32, copy=False)
    blobs = detect_granules_hmaxima(
        target_image,
        h=h_maxima_h,
        min_distance=min_distance,
        spot_radius=spot_radius,
        smoothing_sigma=smoothing_sigma,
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
        title=f"{image_path.name} | h-maxima",
    )
    _save_overlay_figure(figure, output_overlay)

    return DetectionResult(
        image_path=image_path,
        mask_path=loaded_mask_path,
        image=image,
        cell_labels=cell_labels,
        top_hat_image=top_hat_image,
        opened_image=opened_image,
        screened_cell_ids=screened_cell_ids,
        detection_threshold=float(h_maxima_h),
        spots=spots,
        overlay_figure=figure,
    )


def detect_granules_hmaxima(
    image: np.ndarray,
    *,
    h: float,
    min_distance: float,
    spot_radius: float,
    smoothing_sigma: float,
) -> np.ndarray:
    if smoothing_sigma > 0:
        working_image = filters.gaussian(image, sigma=float(smoothing_sigma), preserve_range=True).astype(
            np.float32,
            copy=False,
        )
    else:
        working_image = image.astype(np.float32, copy=False)

    maxima_mask = morphology.h_maxima(working_image, h=float(h))
    if not np.any(maxima_mask):
        return np.zeros((0, 3), dtype=np.float32)

    labels = measure.label(maxima_mask)
    blobs: list[list[float]] = []
    for prop in measure.regionprops(labels, intensity_image=working_image):
        y, x = prop.centroid_weighted
        radius = max(float(spot_radius), float(prop.equivalent_diameter_area) / 2.0)
        blobs.append([float(y), float(x), radius])

    if not blobs:
        return np.zeros((0, 3), dtype=np.float32)

    return _deduplicate_blobs(
        np.asarray(blobs, dtype=np.float32),
        image=working_image,
        min_distance=min_distance,
    )


def _deduplicate_blobs(
    blobs: np.ndarray,
    *,
    image: np.ndarray,
    min_distance: float,
) -> np.ndarray:
    if len(blobs) < 2:
        return blobs.astype(np.float32, copy=False)

    height, width = image.shape
    ranked: list[tuple[float, float, int]] = []
    for index, blob in enumerate(blobs):
        iy = int(np.clip(round(float(blob[0])), 0, height - 1))
        ix = int(np.clip(round(float(blob[1])), 0, width - 1))
        ranked.append((float(image[iy, ix]), float(blob[2]), index))

    keep_indices: list[int] = []
    suppressed = np.zeros(len(blobs), dtype=bool)
    for _intensity, _radius, index in sorted(ranked, reverse=True):
        if suppressed[index]:
            continue
        keep_indices.append(index)
        distances = np.linalg.norm(blobs[:, :2] - blobs[index, :2], axis=1)
        suppressed |= distances < float(min_distance)
        suppressed[index] = True

    kept = blobs[np.asarray(keep_indices, dtype=int)]
    return kept.astype(np.float32, copy=False)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stress granule segmentation using h-maxima detection.")
    parser.add_argument("image_path", nargs="?", help="Optional TIFF image path or sample file name.")
    parser.add_argument("--all", action="store_true", default=False, help="Run all TIFF files in samples/.")
    parser.add_argument("--samples-dir", default=str(PROJECT_ROOT / "samples"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--output-csv", default="spots.csv", help="Path to the output CSV file.")
    parser.add_argument("--output-overlay", default="overlay.png", help="Path to the output overlay image.")
    parser.add_argument("--mask-path", default=None, help="Optional label mask TIFF path.")
    parser.add_argument("--use-cellpose", action="store_true", default=False)
    parser.add_argument("--cellpose-gpu", action="store_true", default=False)
    parser.add_argument("--cellpose-model-type", default="cyto2")
    parser.add_argument("--cellpose-diameter", type=float, default=100.0)
    parser.add_argument("--cellprob-threshold", type=float, default=-2.0)
    parser.add_argument("--downsample-factor", type=int, default=4)
    parser.add_argument("--bg-sigma", type=float, default=20.0)
    parser.add_argument("--top-hat-radius", type=int, default=None)
    parser.add_argument("--screen-min-area", type=int, default=100)
    parser.add_argument("--screen-min-max-intensity", type=float, default=0.003)
    parser.add_argument("--kurtosis-threshold", type=float, default=5.0)
    parser.add_argument("--skewness-threshold", type=float, default=1.5)
    parser.add_argument("--h-maxima-h", type=float, default=DEFAULT_H_MAXIMA_H)
    parser.add_argument("--min-distance", type=float, default=DEFAULT_MIN_DISTANCE)
    parser.add_argument("--spot-radius", type=float, default=DEFAULT_SPOT_RADIUS)
    parser.add_argument("--smoothing-sigma", type=float, default=DEFAULT_SMOOTHING_SIGMA)
    parser.add_argument("--local-contrast-ratio", type=float, default=0.04)
    parser.add_argument("--local-min-intensity", type=float, default=0.001)
    parser.add_argument("--edge-ratio", type=float, default=0.45)
    parser.add_argument("--linear-max-distance", type=float, default=20.0)
    parser.add_argument("--linear-angle-tolerance-deg", type=float, default=15.0)
    return parser


def _default_output_paths(image_path: Path, results_dir: Path) -> tuple[Path, Path]:
    stem = image_path.stem
    return (
        results_dir / f"{stem}_hmaxima_segmentation.csv",
        results_dir / f"{stem}_hmaxima_segmentation.png",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    samples_dir = Path(args.samples_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        image_path = resolve_image_path(args.image_path, samples_dir)
        if args.all:
            image_paths = collect_sample_paths(samples_dir)
        elif image_path is not None:
            image_paths = [image_path]
        else:
            image_paths = prompt_for_selection(collect_sample_paths(samples_dir))

        for path in image_paths:
            output_csv = Path(args.output_csv)
            output_overlay = Path(args.output_overlay)
            if args.output_csv == "spots.csv" and args.output_overlay == "overlay.png":
                output_csv, output_overlay = _default_output_paths(path, results_dir)

            result = detect_spots_hmaxima(
                image_path=path,
                output_csv=output_csv,
                output_overlay=output_overlay,
                mask_path=args.mask_path,
                use_cellpose=args.use_cellpose,
                cellpose_gpu=args.cellpose_gpu,
                cellpose_model_type=args.cellpose_model_type,
                cellpose_diameter=args.cellpose_diameter,
                cellprob_threshold=args.cellprob_threshold,
                downsample_factor=args.downsample_factor,
                bg_sigma=args.bg_sigma,
                top_hat_radius=args.top_hat_radius,
                screen_min_area=args.screen_min_area,
                screen_min_max_intensity=args.screen_min_max_intensity,
                kurtosis_threshold=args.kurtosis_threshold,
                skewness_threshold=args.skewness_threshold,
                h_maxima_h=args.h_maxima_h,
                min_distance=args.min_distance,
                spot_radius=args.spot_radius,
                smoothing_sigma=args.smoothing_sigma,
                local_contrast_ratio=args.local_contrast_ratio,
                local_min_intensity=args.local_min_intensity,
                edge_ratio=args.edge_ratio,
                linear_max_distance=args.linear_max_distance,
                linear_angle_tolerance_deg=args.linear_angle_tolerance_deg,
            )
            print(f"{path.name}\tspots={result.spot_count}\tcsv={output_csv}\toverlay={output_overlay}")
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    return 0


__all__ = [
    "DEFAULT_H_MAXIMA_H",
    "DEFAULT_MIN_DISTANCE",
    "DEFAULT_SPOT_RADIUS",
    "DEFAULT_SMOOTHING_SIGMA",
    "build_argument_parser",
    "detect_granules_hmaxima",
    "detect_spots_hmaxima",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
