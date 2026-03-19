# StressGranule

Stress Granule 検出用のパイプラインです。`masks/<stem>_mask.tif` を優先して使い、無ければ Cellpose で自動生成します。

## いちばん簡単な実行

```bash
uv run stress-granule
```

流れ:

1. コマンドを実行する
2. `samples/` 内のファイル一覧が出る
3. 番号か `all` を入力する
4. `results/<stem>_segmentation.csv` と `results/<stem>_segmentation.png` が出力される

ファイル名を直接指定することもできます。

```bash
uv run stress-granule sample1
uv run stress-granule sample1.tif
uv run stress-granule samples/sample1.tif
uv run stress-granule --all
```

`h_maxima` 版を試す場合:

```bash
uv run stress-granule-hmaxima
uv run stress-granule-hmaxima sample1
```

`h_maxima` 版の主な既定値:

- `h_maxima_h=0.01`
- `smoothing_sigma=1.0`
- `min_distance=6.0`

## Cellpose マスク生成

```bash
uv sync
uv add cellpose==2.2.3
uv run stress-granule-cellpose --all
```

## 主な既定値

- `cellpose_diameter=100`
- `downsample_factor=4`
- `min_sigma=0.46`
- `max_sigma=5.5`
- `threshold_rel=0.025`
- `overlap=0.92`
- `local_contrast_ratio=0.04`
- `local_min_intensity=0.001`
- `edge_ratio=0.45`

## 出力

- `spots.csv`: `y, x, sigma, radius, intensity`
- `overlay.png`: 左に元画像、右に輪郭と検出点を重ねた画像
- `DetectionResult.mask_path`: 使用したマスク
- `DetectionResult.screened_cell_ids`: SG ありと判定された細胞 ID
