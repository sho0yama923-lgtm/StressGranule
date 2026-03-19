from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from skimage import io, transform
from tifffile import imwrite


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class MaskGenerationResult:
    image_path: Path
    mask_path: Path
    mask: np.ndarray

    @property
    def cell_count(self) -> int:
        return int(np.max(self.mask)) if self.mask.size else 0


def load_tiff_2d(path: Path, downsample_factor: int = 4) -> np.ndarray:
    image = io.imread(path)
    array = np.asarray(image)
    while array.ndim > 2:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D TIFF image after slicing. shape={array.shape}")

    if downsample_factor > 1:
        reduced = transform.downscale_local_mean(array, (downsample_factor, downsample_factor))
        if array.dtype == np.uint8:
            array = np.clip(reduced, 0, 255).astype(np.uint8)
        elif array.dtype == np.uint16:
            array = np.clip(reduced, 0, 65535).astype(np.uint16)
        else:
            array = reduced.astype(np.float32)
    elif array.dtype not in (np.uint8, np.uint16, np.float32):
        array = array.astype(np.float32)

    return array


def build_cellpose_model(*, use_gpu: bool = False, model_type: str = "cyto2"):
    try:
        from cellpose import models
    except ImportError as exc:
        raise ImportError(
            "Cellpose is not installed. Install cellpose==2.2.3 to generate masks."
        ) from exc

    return models.Cellpose(gpu=use_gpu, model_type=model_type)


def run_cellpose_single(
    model,
    image: np.ndarray,
    *,
    diameter: float,
    channels: tuple[int, int] = (0, 0),
    cellprob_threshold: float = -2.0,
) -> np.ndarray:
    masks, _flows, _styles, _diams = model.eval(
        image,
        diameter=float(diameter),
        channels=list(channels),
        cellprob_threshold=float(cellprob_threshold),
    )
    labels = np.asarray(masks, dtype=np.uint16)
    if labels.ndim != 2:
        raise ValueError(f"Cellpose returned a non-2D mask. shape={labels.shape}")
    return labels


def collect_tiff_paths(samples_dir: Path) -> list[Path]:
    exts = {".tif", ".tiff"}
    return sorted([path for path in samples_dir.iterdir() if path.suffix.lower() in exts])


def generate_cell_masks(
    image_paths: Iterable[Path],
    *,
    output_dir: Path,
    use_gpu: bool = False,
    model_type: str = "cyto2",
    downsample_factor: int = 4,
    diameter_original: float = 400.0,
    cellprob_threshold: float = -2.0,
    channels: tuple[int, int] = (0, 0),
    model=None,
    runner=None,
) -> list[MaskGenerationResult]:
    image_paths = [Path(path) for path in image_paths]
    output_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        model = build_cellpose_model(use_gpu=use_gpu, model_type=model_type)
    if runner is None:
        runner = run_cellpose_single

    diameter = float(diameter_original) / max(1, int(downsample_factor))
    results: list[MaskGenerationResult] = []

    for image_path in image_paths:
        image = load_tiff_2d(image_path, downsample_factor=downsample_factor)
        mask = runner(
            model,
            image,
            diameter=diameter,
            channels=channels,
            cellprob_threshold=cellprob_threshold,
        )
        mask_path = output_dir / f"{image_path.stem}_mask.tif"
        imwrite(mask_path, mask.astype(np.uint16, copy=False))
        results.append(MaskGenerationResult(image_path=image_path, mask_path=mask_path, mask=mask))

    return results


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Cellpose cell masks for StressGranule samples."
    )
    parser.add_argument("paths", nargs="*", help="Optional TIFF paths. If omitted with --all, samples/ is used.")
    parser.add_argument("--samples-dir", default=str(PROJECT_ROOT / "samples"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "masks"))
    parser.add_argument("--all", action="store_true", dest="process_all", default=False)
    parser.add_argument("--gpu", action="store_true", default=False)
    parser.add_argument("--model-type", default="cyto2")
    parser.add_argument("--downsample-factor", type=int, default=4)
    parser.add_argument("--diameter-original", type=float, default=400.0)
    parser.add_argument("--cellprob-threshold", type=float, default=-2.0)
    return parser


def _resolve_input_paths(args: argparse.Namespace) -> list[Path]:
    if args.paths:
        return [Path(path) for path in args.paths]
    if args.process_all:
        return collect_tiff_paths(Path(args.samples_dir))
    raise ValueError("Provide TIFF paths or use --all.")


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        image_paths = _resolve_input_paths(args)
        if not image_paths:
            raise ValueError("No TIFF files were found to process.")
        results = generate_cell_masks(
            image_paths,
            output_dir=Path(args.output_dir),
            use_gpu=args.gpu,
            model_type=args.model_type,
            downsample_factor=args.downsample_factor,
            diameter_original=args.diameter_original,
            cellprob_threshold=args.cellprob_threshold,
        )
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    for result in results:
        print(f"{result.image_path.name}\tcell_count={result.cell_count}\tmask={result.mask_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
