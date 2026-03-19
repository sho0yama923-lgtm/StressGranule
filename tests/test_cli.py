from __future__ import annotations

from pathlib import Path

from stress_granule import cli


def test_resolve_image_path_accepts_sample_basename(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    image_path = samples_dir / "sample1.tif"
    image_path.write_bytes(b"fake")

    resolved = cli.resolve_image_path("sample1", samples_dir)

    assert resolved == image_path


def test_default_output_paths_point_to_results_dir(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    csv_path, overlay_path = cli.default_output_paths(Path("sample1.tif"), results_dir)

    assert csv_path == results_dir / "sample1_segmentation.csv"
    assert overlay_path == results_dir / "sample1_segmentation.png"
