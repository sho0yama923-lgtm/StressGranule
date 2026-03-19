from __future__ import annotations

import argparse
from pathlib import Path

from . import pipeline


def build_argument_parser() -> argparse.ArgumentParser:
    parser = pipeline.build_argument_parser()
    image_action = next(action for action in parser._actions if action.dest == "image_path")
    image_action.nargs = "?"
    image_action.help = "Optional TIFF image path or sample file name."

    parser.description = "Run stress granule segmentation with simple sample selection."
    parser.add_argument("--all", action="store_true", default=False, help="Run all TIFF files in samples/.")
    parser.add_argument("--samples-dir", default=str(pipeline.PROJECT_ROOT / "samples"))
    parser.add_argument("--results-dir", default=str(pipeline.PROJECT_ROOT / "results"))
    return parser


def collect_sample_paths(samples_dir: Path) -> list[Path]:
    return sorted(path for path in samples_dir.iterdir() if path.suffix.lower() in {".tif", ".tiff"})


def resolve_image_path(image_arg: str | None, samples_dir: Path) -> Path | None:
    if image_arg is None:
        return None

    raw = Path(image_arg)
    if raw.exists():
        return raw

    candidates = [
        samples_dir / image_arg,
        samples_dir / f"{image_arg}.tif",
        samples_dir / f"{image_arg}.tiff",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    stem_matches = [path for path in collect_sample_paths(samples_dir) if path.stem == image_arg]
    if len(stem_matches) == 1:
        return stem_matches[0]
    if len(stem_matches) > 1:
        raise ValueError(f"Multiple sample files matched '{image_arg}'. Use an explicit file name.")
    raise FileNotFoundError(f"Image file was not found: {image_arg}")


def prompt_for_selection(sample_paths: list[Path]) -> list[Path]:
    if not sample_paths:
        raise ValueError("No TIFF files were found in samples/.")

    print("Select file to run:")
    for index, path in enumerate(sample_paths, start=1):
        print(f"  {index}: {path.name}")
    print("  all: run all files")

    while True:
        response = input("Choice: ").strip().lower()
        if response == "all":
            return sample_paths
        if response.isdigit():
            index = int(response) - 1
            if 0 <= index < len(sample_paths):
                return [sample_paths[index]]
        print("Enter a file number or 'all'.")


def default_output_paths(image_path: Path, results_dir: Path) -> tuple[Path, Path]:
    stem = image_path.stem
    return (
        results_dir / f"{stem}_segmentation.csv",
        results_dir / f"{stem}_segmentation.png",
    )


def run_one(args: argparse.Namespace, image_path: Path, results_dir: Path) -> pipeline.DetectionResult:
    output_csv = Path(args.output_csv)
    output_overlay = Path(args.output_overlay)
    if args.output_csv == "spots.csv" and args.output_overlay == "overlay.png":
        output_csv, output_overlay = default_output_paths(image_path, results_dir)

    return pipeline.detect_spots_log(
        image_path=image_path,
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
            result = run_one(args, path, results_dir)
            output_csv, output_overlay = default_output_paths(path, results_dir)
            if args.output_csv != "spots.csv" or args.output_overlay != "overlay.png":
                output_csv = Path(args.output_csv)
                output_overlay = Path(args.output_overlay)
            print(f"{path.name}\tspots={result.spot_count}\tcsv={output_csv}\toverlay={output_overlay}")
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    return 0


__all__ = [
    "build_argument_parser",
    "collect_sample_paths",
    "default_output_paths",
    "main",
    "prompt_for_selection",
    "resolve_image_path",
]
