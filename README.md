# Heuristic SAM

Click to segment an object with **7,948 bytes of JavaScript**. The function runs on raw pixels with no training, model weights, or runtime dependencies.

On **COCO-MVal**, Heuristic SAM reached **79.39%** mean IoU with five fixed clicks per target. SAM 2.1 Tiny scored **75.46%** with the same clicks. With just one click, SAM 2.1 Tiny led on all three datasets shown here.

<p align="center">
  <img src="assets/demo.webp" width="270" alt="A click selects a llama. The animation shows how regions merge into a mask, then compares scores across three datasets.">
</p>

[Readable source](src/segment.js) · [Standalone JavaScript](dist/segment.js) · [Reproduce the results](#reproduce-the-results)

## Use it

Load [dist/segment.js](dist/segment.js) as a classic script. This example assumes the first canvas on the page already contains a photo.

```html
<script src="dist/segment.js"></script>
<script>
  const canvas = document.querySelector("canvas")
  const { width, height } = canvas
  const ctx = canvas.getContext("2d")
  const image = ctx.getImageData(0, 0, width, height)
  const mask = segment(image.data, width, height, [
    [120, 80, 1], // a point inside the object
    [24, 36, 0],  // a point on the background
  ])
</script>
```

Each click is `[x, y, label]` in integer pixel coordinates from the top left. Use `1` for foreground and `0` for background. The result is a `Uint8Array` with one value per pixel. Read `mask[y * width + x]` to check whether a pixel belongs to the object.

## How it works

1. Average RGB values in 3 × 3 cells and merge neighboring cells into a hierarchy of regions.
2. Generate candidate masks from click distances, color histograms, and edges. With only a foreground click, try several object sizes and shapes.
3. Score candidates by how well they fit the clicks and image boundaries. Combine their votes, then use region adjacency to refine the contour across color changes.
4. Fill enclosed gaps, refine the boundary at pixel resolution, and enforce the click labels.

A single click can be ambiguous, especially on small objects. The algorithm can follow a strong internal edge and stop before it reaches the object's outer boundary.

## Results

Mean foreground intersection over union (IoU), averaged per target. Each column uses the first 1, 3, or 5 clicks from the same sequence. Higher is better.

| Dataset | Targets | Method | 1 click | 3 clicks | 5 clicks |
| --- | ---: | --- | ---: | ---: | ---: |
| COCO-MVal | 800 | Heuristic SAM | 52.15% | **74.66%** | **79.39%** |
| COCO-MVal | 800 | SAM 2.1 Tiny | **62.26%** | 74.48% | 75.46% |
| Oxford iSeg | 121 | Heuristic SAM | 64.19% | 74.55% | 82.38% |
| Oxford iSeg | 121 | SAM 2.1 Tiny | **74.90%** | **82.95%** | **82.55%** |
| Berkeley | 100 | Heuristic SAM | 63.67% | 77.31% | 81.36% |
| Berkeley | 100 | SAM 2.1 Tiny | **80.59%** | **89.14%** | **86.23%** |

The evaluator uses the ground truth to place **five fixed clicks** in advance, alternating foreground and background, starting with foreground. Both methods receive the same image and clicks. Each run starts with no previous mask. Since the clicks do not adapt to errors, additional clicks can lower IoU.

<details>
<summary>Image sizes, dataset splits, and SAM settings</summary>

- Resize proportionally to a maximum side of 512 pixels without upscaling. Map binary predictions back to the original resolution with nearest-neighbor interpolation for scoring.
- For Oxford iSeg, shuffle sorted filenames with NumPy's `default_rng(42)`. Use the first 30 images for development and the remaining 121 for evaluation. Ignore pixels labeled 128.
- Berkeley has 100 targets in 96 images. Sixteen images also occur in Oxford iSeg. Use the blue channel for labels, with values above 128 as foreground and 128 ignored.
- COCO-MVal has 800 target masks from 722 images. Score each target separately.
- Run SAM 2.1 Hiera Tiny on CPU in FP32 with four PyTorch threads for Oxford and five for the other datasets. Thread count can affect pixels near the mask threshold. For one click, select the candidate with the highest predicted quality. For three or five clicks, request a single mask.

</details>

## Reproduce the results

Run these commands from the repository root. The evaluation used Node.js 24 and Python 3.13. The Python packages are only needed for benchmarking.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

### Heuristic SAM alone

Download `images.tgz` and `images-gt.tgz` from [Oxford iSeg](https://www.robots.ox.ac.uk/~vgg/data/iseg/) into `data/`. Leave the archives compressed.

```sh
python tools/evaluate.py --split test
```

### Compare with SAM 2.1 Tiny

Install the [SAM 2 revision used in the experiment](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4). The CPU evaluation skips the optional CUDA extension.

```sh
python -m pip install setuptools torch==2.8.0 torchvision==0.23.0
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation \
  https://github.com/facebookresearch/sam2/archive/2b90b9f5ceec907a1c18123530e92e794ad901a4.tar.gz
```

Save the [Tiny checkpoint](https://huggingface.co/facebook/sam2.1-hiera-tiny/blob/main/sam2.1_hiera_tiny.pt) as `data/sam2.1_hiera_tiny.pt`. For COCO-MVal, put [COCO_MVal.zip](https://drive.google.com/file/d/1oz1VT8YqykQFfx_Vtp_wtYFGz5mYBOnp/view) in the same directory.

```sh
python tools/evaluate_external.py data data/sam2.1_hiera_tiny.pt --dataset COCO_MVal
```

Replace `COCO_MVal` with `Oxford` or `Berkeley` to run another comparison. Oxford uses the two archives above. For Berkeley, download [Berkeley.zip](https://drive.google.com/file/d/1yStolKW8AnS5rYm3VhgnID_XReNCXbEJ/view) from the [RClicks collection](https://github.com/emb-ai/rclicks#prepare-datasets--models-checkpoints) and keep it intact in `data/`. The scripts write per-target scores, click coordinates, and predicted masks under `results/`.

### Verify the size

```sh
npx --yes terser@5.51.4 src/segment.js -c passes=3 -m --ecma 2020 -o dist/segment.js
wc -c < dist/segment.js
```

The **7,948 bytes** count only the minified JavaScript before gzip. The **156 MB** figure in the demo measures the SAM 2.1 Tiny checkpoint. Both sizes exclude runtime software, evaluation tools, and data.

## License

The code is available under the [MIT License](LICENSE). The datasets, example images, and SAM 2.1 weights remain subject to their respective terms.
