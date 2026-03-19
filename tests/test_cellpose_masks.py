from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage import io

from stress_granule.cellpose_masks import generate_cell_masks, load_tiff_2d


def test_load_tiff_2d_downsamples_uint16(tmp_path: Path) -> None:
    image = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 10).astype(np.uint16)
    path = tmp_path / "input.tif"
    io.imsave(path, image, check_contrast=False)

    loaded = load_tiff_2d(path, downsample_factor=2)

    assert loaded.shape == (4, 4)
    assert loaded.dtype == np.uint16


def test_generate_cell_masks_writes_mask_files_with_runner(tmp_path: Path) -> None:
    image = np.full((16, 16), 100, dtype=np.uint16)
    image_path = tmp_path / "sample.tif"
    output_dir = tmp_path / "masks"
    io.imsave(image_path, image, check_contrast=False)

    class FakeModel:
        pass

    def fake_runner(model, image, *, diameter, channels, cellprob_threshold):
        assert isinstance(model, FakeModel)
        assert diameter == 100.0
        assert channels == (0, 0)
        assert cellprob_threshold == -2.0
        mask = np.zeros_like(image, dtype=np.uint16)
        mask[2:8, 3:9] = 1
        return mask

    results = generate_cell_masks(
        [image_path],
        output_dir=output_dir,
        downsample_factor=4,
        diameter_original=400.0,
        model=FakeModel(),
        runner=fake_runner,
    )

    assert len(results) == 1
    result = results[0]
    assert result.cell_count == 1
    assert result.mask_path == output_dir / "sample_mask.tif"
    assert result.mask_path.exists()

    saved_mask = io.imread(result.mask_path)
    assert saved_mask.dtype == np.uint16
    assert int(saved_mask.max()) == 1
