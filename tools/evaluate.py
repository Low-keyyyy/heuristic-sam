"""Score the standalone predictor on Oxford iSeg with fixed 1/3/5-click prompts."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import tarfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CORE = ROOT / "dist/segment.js"
CLICKS = (1, 3, 5)


def oxford_samples(directory, split):
    """Use the same seeded split for standalone and paired evaluation."""
    def load(filename):
        with tarfile.open(directory / filename) as archive:
            return {
                Path(f.name).stem: archive.extractfile(f).read()
                for f in archive if f.isfile()
            }

    images, masks = load("images.tgz"), load("images-gt.tgz")
    assert len(images) == 151 and images.keys() == masks.keys()
    keys = np.random.default_rng(42).permutation(sorted(images))
    for key in {"dev": keys[:30], "test": keys[30:]}[split]:
        yield sample(key, images[key], Image.open(io.BytesIO(masks[key])))


def sample(key, image, truth):
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    assert photo.size == truth.size, key
    photo.thumbnail((512, 512))
    small = truth.resize(photo.size, Image.Resampling.NEAREST)
    return key, photo, truth, prompts(np.asarray(small))


def prompts(mask):
    """Alternate foreground and nearby background. Spread same-sign clicks apart."""
    def distance(region):
        padded = np.pad(region.astype("uint8"), 1)
        return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]

    fg = mask == 255
    radius = max(5, distance(fg).max() * 0.95)
    band = cv2.distanceTransform((~fg).astype("uint8"), cv2.DIST_L2, 5)
    bg = (mask == 0) & (band <= radius)
    if not bg.any():
        bg = mask == 0
    yy, xx = np.indices(mask.shape)
    points = []
    for label in (1, 0, 1, 0, 1):
        valid = fg if label else bg
        score = distance(valid)
        distances = [(xx - x) ** 2 + (yy - y) ** 2 for x, y, f in points if f == label]
        if distances:
            score = score * np.minimum.reduce(distances) ** 0.38
        y, x = np.unravel_index(score.argmax(), score.shape)
        assert valid[y, x]
        points.append([int(x), int(y), label])
    return points


def iou(mask, truth):
    """Score at the original resolution, ignoring uncertain pixels."""
    target = np.asarray(truth)
    fg = target == 255
    pred = np.asarray(mask.resize(truth.size, Image.Resampling.NEAREST)) & (target != 128)
    return int((fg & pred).sum()) / int((fg | pred).sum())


def predict(engine, photo, points):
    header = np.array([*photo.size, *sum(points, [])], dtype="<u4")
    engine.stdin.write(header.tobytes() + photo.convert("RGBA").tobytes())
    engine.stdin.flush()
    masks = []
    for count in CLICKS:
        raw = engine.stdout.read(photo.width * photo.height)
        binary = np.frombuffer(raw, dtype="uint8").reshape(photo.height, photo.width)
        assert all(binary[y, x] == label for x, y, label in points[:count])
        masks.append(Image.fromarray(binary > 0))
    return masks


def predictions(samples, workers):
    """Keep at most one image per Node process in flight, in dataset order."""
    command = ["node", ROOT / "tools/run.cjs", CORE, *map(str, CLICKS)]
    with ExitStack() as stack:
        engines = [stack.enter_context(subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )) for _ in range(workers)]
        pool = stack.enter_context(ThreadPoolExecutor(workers))
        pending = deque()
        for i, item in enumerate(samples):
            if len(pending) == workers:
                yield pending.popleft()
            _, photo, _, points = item
            task = pool.submit(predict, engines[i % workers], photo, points)
            pending.append((item, task))
        yield from pending


def evaluate(name, samples, output, workers, baseline=None):
    """Write a complete split, preserving the Oxford and paired CSV formats."""
    output.mkdir(parents=True, exist_ok=True)
    header = ["image", *CLICKS, "points_xyz"]
    if baseline:
        columns = [f"{m}_{n}" for m in ("heuristic", "sam2") for n in CLICKS]
        header = ["image", "width", "height", "points_xyz", *columns]

    with TemporaryDirectory(dir=output) as tmp:
        scores = Path(tmp) / f"{name}.csv"
        masks = Path(tmp) / (f"{name}-masks.zip" if baseline else "masks.zip")
        archive = nullcontext() if name == "dev" else ZipFile(masks, "w", ZIP_DEFLATED)
        with archive as out, scores.open("w", newline="") as table:
            writer = csv.writer(table)
            writer.writerow(header)
            if out:
                out.comment = hashlib.sha256(CORE.read_bytes()).hexdigest().encode()
            totals = np.zeros(len(CLICKS) * (2 if baseline else 1))
            for count, (item, task) in enumerate(predictions(samples, workers), 1):
                key, photo, truth, points = item
                # Run SAM on the main thread while Node segments the same input.
                sam = baseline(photo, points) if baseline else []
                values = []
                for prefix, group in [("heuristic/" if baseline else "", task.result()), ("sam2/", sam)]:
                    for n, mask in zip(CLICKS, group):
                        assert mask.size == photo.size and mask.mode == "1"
                        values.append(iou(mask, truth))
                        if out:
                            with out.open(f"{prefix}{key}-{n}.png", "w") as file:
                                mask.save(file, "PNG")
                clicks = json.dumps(points)
                row = [*photo.size, clicks, *values] if baseline else [*values, clicks]
                writer.writerow([key, *row])
                totals += values
                if baseline and count % 10 == 0:
                    print(name, count, "mean IoU %", (100 * totals / count).round(2), flush=True)
        scores.replace(output / scores.name)
        if masks.exists():
            masks.replace(output / masks.name)
    if not baseline or count % 10:
        print(name, count, "mean IoU %", (100 * totals / count).round(2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), help="Defaults to both splits")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    splits = [args.split] if args.split else ("dev", "test")
    for split in splits:
        evaluate(split, oxford_samples(DATA, split), RESULTS, args.workers)


if __name__ == "__main__":
    main()
