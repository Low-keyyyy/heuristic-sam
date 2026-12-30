"""Compare Heuristic SAM and SAM 2.1 Tiny with identical clicks."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from evaluate import CLICKS, RESULTS, evaluate, oxford_samples, sample

SPLITS = {
    "Berkeley": ("images", "masks", 100),
    "COCO_MVal": ("img", "gt", 800),
}
CHECKPOINT_SHA = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"


def samples(directory, name):
    if name == "Oxford":
        yield from oxford_samples(directory, "test")
    else:
        with ZipFile(directory / f"{name}.zip") as archive:
            yield from cases(archive, name)


def cases(archive, dataset):
    """Use the RClicks/RITM foreground convention, then the Oxford preprocessing."""
    photos, masks, count = SPLITS[dataset]
    images = sorted(
        n for n in archive.namelist() if n.startswith(f"{dataset}/{photos}/") and n.endswith(".jpg")
    )
    assert len(images) == len(set(images)) == count
    for filename in images:
        key = Path(filename).stem
        label = archive.read(f"{dataset}/{masks}/{key}.png")
        rgb = np.asarray(Image.open(io.BytesIO(label)).convert("RGB"))
        if dataset == "Berkeley":
            blue = rgb[:, :, 2]
            mask = np.where(blue == 128, 128, (blue > 128) * 255)
        else:
            mask = rgb.any(axis=2) * 255
        yield sample(key, archive.read(filename), Image.fromarray(mask.astype("uint8")))


def sam_masks(model, photo, points):
    model.set_image(np.array(photo))
    xy = np.asarray(points, dtype=np.int32)
    predictions = []
    for n in CLICKS:
        masks, scores, _ = model.predict(
            point_coords=xy[:n, :2], point_labels=xy[:n, 2], multimask_output=(n == 1)
        )
        predictions.append(Image.fromarray(masks[scores.argmax()] > 0))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Directory containing the original dataset archives")
    parser.add_argument("checkpoint", type=Path, help="Meta sam2.1_hiera_tiny.pt")
    parser.add_argument("--output", type=Path, default=RESULTS / "external")
    parser.add_argument("--dataset", choices=(*SPLITS, "Oxford"),
                        help="Defaults to Berkeley and COCO_MVal")
    parser.add_argument("--workers", type=int, default=3, help="Number of independent Node workers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        parser.error("Expected the official SAM 2.1 Hiera Tiny checkpoint")
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cv2.setNumThreads(1)
    # Match the original CPU runs. Reduction order can affect pixels near the mask threshold.
    torch.set_num_threads(4 if args.dataset == "Oxford" else 5)
    model = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml", str(args.checkpoint), device="cpu"
    ))

    def baseline(photo, points):
        return sam_masks(model, photo, points)

    datasets = [args.dataset] if args.dataset else SPLITS
    with torch.inference_mode():
        for name in datasets:
            evaluate(name, samples(args.archives, name), args.output, args.workers, baseline)


if __name__ == "__main__":
    main()
