"""Depth generation stage: Depth Pro 2 + YOLO (breast) + OpenCV.

This is the logic from the original kantai3d-depth-gen/run.py, refactored so
it can be *imported* (no module-level side effects). pipeline.py calls ``run()``.

Weight paths default to ./checkpoints; pass ``checkpoint_dir`` to override.
"""

import os
import time

import cv2
import numpy as np
import torch

CONF_THRESHOLD = 0.5
IMG_SIZE = 640
CHECKPOINT_DIR = "checkpoints"
DEPTH_MODEL = "depthpro2-h"

_BREAST_SEG = "BreastSeg.pt"
_BREAST_SIZE = "BreastSize.pt"


def _sync(device):
    """Block until pending GPU work finishes, so timings are accurate.

    MPS/CUDA inference is asynchronous; without this a timed stage can report
    near-zero because it only queued the work.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _get_average_intensity(image, mask):
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return 0.0
    return float(np.mean(image[mask_bool]))


def _second_brightest_neighbor_filter(image, kernel_size=3):
    """Return, per pixel, the second-highest value in a ``kernel_size`` window.

    A max filter (``cv2.dilate``) pushes the nearest depth into the transparent
    fringe, but it also promotes single-pixel noise.  Taking the 2nd highest
    keeps the edge expansion while ignoring the brightest outlier.  Borders
    replicate, so the sprite edge behaves as before.
    """
    if image.ndim == 3:
        return np.stack(
            [_second_brightest_neighbor_filter(image[..., c], kernel_size)
             for c in range(image.shape[2])], axis=-1)
    k = kernel_size // 2
    pad = cv2.copyMakeBorder(image, k, k, k, k, cv2.BORDER_REPLICATE)
    h, w = image.shape[:2]
    stack = np.empty((kernel_size * kernel_size, h, w), dtype=image.dtype)
    i = 0
    for dy in range(kernel_size):
        for dx in range(kernel_size):
            stack[i] = pad[dy:dy + h, dx:dx + w]
            i += 1
    return np.partition(stack, -2, axis=0)[-2]


def _fast_box_blur_integral(image, kernel_size=41):
    image = image.astype(np.uint8) if image.dtype != np.uint8 else image
    height, width = image.shape
    integral = cv2.integral(image)
    half_k = kernel_size // 2
    ys = np.arange(height, dtype=np.int64)[:, None]
    xs = np.arange(width, dtype=np.int64)[None, :]
    y1 = np.maximum(ys - half_k, 0)
    y2 = np.minimum(ys + half_k + 1, height)
    x1 = np.maximum(xs - half_k, 0)
    x2 = np.minimum(xs + half_k + 1, width)
    yu = np.minimum(y2 + 1, height)
    xu = np.minimum(x2 + 1, width)
    area_sum = (
        integral[yu, xu]
        - integral[yu, x1]
        - integral[y1, xu]
        + integral[y1, x1]
    )
    area = (y2 - y1) * (x2 - x1)
    blurred = (area_sum / area).astype(np.float32)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def _perform_segmentation(model, img):
    results = model.predict(source=img, conf=CONF_THRESHOLD, imgsz=IMG_SIZE, verbose=False)
    height, width = img.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    if results[0].masks is not None:
        for mask_data in results[0].masks.data:
            m = mask_data.cpu().numpy()
            m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            mask = np.maximum(mask, (m > 0).astype(np.uint8) * 255)
    return mask


def _detect_breast_size(model, img):
    results = model.predict(source=img, conf=CONF_THRESHOLD, imgsz=IMG_SIZE, verbose=False)
    detections = []
    for result in results:
        if result.boxes is not None:
            for _box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                detections.append({"confidence": float(conf), "class": int(cls)})
    if not detections:
        return -1
    return max(detections, key=lambda x: x["confidence"])["class"]


def run(input_dir, output_dir, checkpoint_dir=None, only_files=None,
        post_process=False):
    """Generate depth maps for every *.png in input_dir into output_dir.

    ``checkpoint_dir``: folder holding the YOLO .pt weights.
    ``only_files``: optional iterable of file names to process (relative to
    input_dir). When given, the folder listing is skipped -- pipeline.py
    passes the exact new files it just downloaded.
    ``post_process``: apply the legacy editor depth styling (body-relative
    offset from the alpha mask, /4 compression, transparent-area fill).
    Disabled by default: the stage emits the raw normalised inverse depth,
    not the restyled map.

    The estimator is fixed to Depth Pro 2 H+ (``DEPTH_MODEL``); the smaller
    presets were not good enough on this artwork to keep as options.
    """
    from ultralytics import YOLO
    import depth_pro_2

    ckpt = os.path.abspath(checkpoint_dir or CHECKPOINT_DIR)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    elif device.type == "cpu":
        print("Running on CPU")

    os.makedirs(output_dir, exist_ok=True)

    print(f"Depth model: {DEPTH_MODEL}")
    model, transform = depth_pro_2.create_model_and_transforms(
        DEPTH_MODEL, device=device
    )
    model.eval()
    print(f"Model is running on: {next(model.parameters()).device}")

    if post_process:
        breast_seg_model = YOLO(os.path.join(ckpt, _BREAST_SEG))
        breast_size_model = YOLO(os.path.join(ckpt, _BREAST_SIZE))
    else:
        breast_seg_model = breast_size_model = None

    if only_files is not None:
        files = [f for f in only_files if f.lower().endswith(".png")]
    else:
        files = [f for f in os.listdir(input_dir) if f.lower().endswith(".png")]

    for image_file in files:
        input_path = os.path.join(input_dir, image_file)
        output_path = os.path.join(output_dir, image_file)

        if os.path.exists(output_path):
            print(f"Skipping {image_file}: output exists")
            continue

        try:
            total_t0 = time.perf_counter()

            t0 = time.perf_counter()
            original = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
            t_read = time.perf_counter() - t0
            if original is None:
                raise ValueError("could not read image")
            # Decode once and derive the 3-channel BGR that IMREAD_COLOR would
            # have returned, instead of reading the same PNG a second time.
            if original.ndim == 3 and original.shape[2] == 4:
                img = original[:, :, :3]
            elif original.ndim == 3:
                img = original
            else:
                img = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

            _sync(device)
            t0 = time.perf_counter()
            if post_process:
                breast_size = _detect_breast_size(breast_size_model, img)
                breast_mask = None
                if breast_size != -1:
                    breast_mask = _fast_box_blur_integral(
                        _perform_segmentation(breast_seg_model, img), 41
                    )
            else:
                breast_size = -1
                breast_mask = None
            _sync(device)
            t_breast = time.perf_counter() - t0

            t0 = time.perf_counter()
            image, f_px = depth_pro_2.load_rgb(input_path)
            prediction = model.infer(transform(image), f_px=f_px)
            depth = prediction["depth"].float().cpu().numpy()
            _sync(device)
            t_depth = time.perf_counter() - t0

            t0 = time.perf_counter()
            inv = 1 / depth
            lo, hi = np.min(inv), np.max(inv)
            if hi > lo:
                depth_norm = ((inv - lo) / (hi - lo) * 255).astype(np.uint8)
            else:
                depth_norm = np.zeros_like(depth, dtype=np.uint8)

            if original.shape[2] == 4:
                alpha = original[:, :, 3]
            else:
                alpha = np.full_like(depth_norm, 255, dtype=np.uint8)

            height, width = depth_norm.shape

            if post_process:
                depth_value = np.where(
                    alpha < 255,
                    _second_brightest_neighbor_filter(depth_norm),
                    depth_norm,
                )
                body_mask = alpha > 0
                body_avg = (_get_average_intensity(depth_norm, body_mask)
                            if np.any(body_mask) else 128.0)
                r_channel = 128 + ((depth_value - body_avg) / 4.0)
                r_channel = np.clip(r_channel, 0, 255).astype(np.uint8)

                if breast_size != -1:
                    b_channel = (breast_mask / 255.0) * (10 + breast_size * 25)
                    b_channel[b_channel < 7] = 0
                    b_channel = b_channel.astype(np.uint8)
                else:
                    b_channel = np.zeros((height, width), dtype=np.uint8)
            else:
                # Raw normalised inverse depth.  Any depth styling is applied
                # as a separate, later step.
                r_channel = depth_norm
                b_channel = np.zeros((height, width), dtype=np.uint8)

            g_channel = np.zeros((height, width), dtype=np.uint8)
            output_image = np.stack([b_channel, g_channel, r_channel], axis=-1)
            t_post = time.perf_counter() - t0

            t0 = time.perf_counter()
            cv2.imwrite(output_path, output_image)
            t_write = time.perf_counter() - t0

            total = time.perf_counter() - total_t0
            print(f"Saved {output_path} (depth={t_depth * 1000:.0f}ms, "
                  f"breast={t_breast * 1000:.0f}ms, "
                  f"read={t_read * 1000:.0f}ms, post={t_post * 1000:.0f}ms, "
                  f"write={t_write * 1000:.0f}ms, total={total * 1000:.0f}ms)")
        except Exception as exc:  # noqa: BLE001
            print(f"Error processing {image_file}: {exc}")
            continue

    print("Depth stage complete!")
