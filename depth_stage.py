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


def _opaque_neighbor_mean_filter(value, alpha, kernel_size=5):
    """Smooth the silhouette band and blank the empty background.

    Target pixels are those with at least one ``alpha < 255`` pixel in their
    ``kernel_size`` (5x5) window, i.e. the fringe and both sides of it.  Each
    target takes the mean depth of *all* ``alpha == 255`` pixels in the same
    window; if there is none, the current depth is kept.  Pixels whose whole
    window is ``alpha == 0`` are set to zero, in both depth bytes.
    """
    v = value.astype(np.float32, copy=False)
    w = (alpha == 255).astype(np.float32)
    kw = (kernel_size, kernel_size)
    num = cv2.boxFilter(v * w, -1, kw, normalize=False,
                        borderType=cv2.BORDER_CONSTANT)
    cnt = cv2.boxFilter(w, -1, kw, normalize=False,
                        borderType=cv2.BORDER_CONSTANT)
    band = cv2.dilate((alpha < 255).astype(np.uint8),
                      np.ones(kw, np.uint8)) > 0
    out = v.copy()
    target = band & (cnt > 0)
    out[target] = num[target] / cnt[target]

    empty = cv2.dilate((alpha > 0).astype(np.uint8),
                       np.ones(kw, np.uint8)) == 0
    out[empty] = 0.0
    return out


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
        post_process=False, depth_encoding="inverse", save_metric_depth=False,
        depth_scale=40.0, depth_compression=1.0, fov_k=1.8,
        height_min=0.5, height_max=2.5):
    """Generate depth maps for every *.png in input_dir into output_dir.

    ``checkpoint_dir``: folder holding the YOLO .pt weights.
    ``only_files``: optional iterable of file names to process (relative to
    input_dir). When given, the folder listing is skipped -- pipeline.py
    passes the exact new files it just downloaded.
    ``post_process``: apply the silhouette fill and, for the inverse encoding,
    the legacy body-relative offset and compression.
    ``depth_encoding``: ``"inverse"`` (default) stores normalised ``1/z`` in
    the red channel; ``"linear"`` stores a centred, reversed linear depth in
    the red channel (64..192); ``"linear16"`` stores the same depth as a
    16-bit value split across R (high byte) and G (low byte), so a browser
    viewer can read the sub-levels without 16-bit PNG support.
    ``depth_scale``: levels per metre at 8-bit scale (default 40).
    ``depth_compression``: extra divisor on that slope (default 1).
    ``fov_k``: canonical field of view as ``f_px / width`` (default 1.8).
    DP2's own focal estimate is rescaled to this, so every sprite is encoded
    as if shot with the same virtual camera.  Set 0 to keep DP2's estimate.
    ``height_min`` / ``height_max``: plausible physical height of a full
    character in metres (default 0.5..2.5).  The implied height is derived
    from the canonical focal length and the sprite's pixel height; if it falls
    outside the band the whole depth map is rescaled to the nearest bound.
    ``save_metric_depth``: also write ``<stem>_depth_cm.png`` (uint16, depth
    in centimetres) and ``<stem>_depth_m.npy`` (float32, metres) next to the
    output.  Exact metric values cannot fit in the 8-bit colour PNG.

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
            if fov_k > 0:
                f_est = prediction.get("focallength_px")
                if f_est:
                    f_ref = fov_k * float(image.shape[1])
                    depth = depth * (f_ref / float(f_est))
            _sync(device)
            t_depth = time.perf_counter() - t0

            t0 = time.perf_counter()
            if original.shape[2] == 4:
                alpha = original[:, :, 3]
            else:
                alpha = np.full(depth.shape, 255, dtype=np.uint8)

            # A full character should be 0.5..2.5 m tall.  The implied height
            # comes from the canonical focal length and the sprite's pixel
            # height; anything outside is rescaled to the nearest bound rather
            # than trusted.
            if height_max > height_min:
                vis = alpha > 0
                if np.any(vis):
                    rows = np.nonzero(vis.any(axis=1))[0]
                    bbox_h = float(rows[-1] - rows[0] + 1)
                    f_ref = fov_k * float(depth.shape[1]) if fov_k > 0 else 0.0
                    z_med = float(np.median(depth[vis]))
                    if bbox_h > 0 and f_ref > 0 and z_med > 0:
                        h_est = z_med * bbox_h / f_ref
                        h_cap = min(max(h_est, height_min), height_max)
                        if h_cap != h_est:
                            depth = depth * (h_cap / h_est)
                            print(f"  ! {image_file}: implied height {h_est:.2f} m "
                                  f"-> {h_cap:.2f} m")

            linear_mode = depth_encoding in ("linear", "linear16")
            height, width = depth.shape
            if linear_mode:
                # Centre first, then apply the fixed levels-per-metre slope.
                # Only the span around the centre gates the range check; the
                # absolute offset is irrelevant once centred.  A trimmed range
                # keeps one far pixel (sky, void) from setting the scale.
                valid = alpha > 0
                vals = depth[valid] if np.any(valid) else depth.ravel()
                lo, hi = (float(x) for x in np.percentile(vals, [0.5, 99.5]))
                clipped = np.clip(depth, lo, hi)
                core = clipped[valid] if np.any(valid) else clipped.ravel()
                center = float(core.mean())
                dev = clipped - center
                max_dev = float(np.max(np.abs(dev[valid]))) if np.any(valid) else 0.0
                target_slope = depth_scale / max(depth_compression, 1e-6)
                slope = target_slope
                if max_dev * slope > 64.0 and max_dev > 0.0:
                    slope = 64.0 / max_dev
                    print(f"  ! {image_file}: centred span +/-{max_dev:.2f} m x "
                          f"{target_slope:g} exceeds 64; compressed to 64..192")
                if depth_encoding == "linear16":
                    # 16-bit units: 32768 is the 8-bit 128 level, same window.
                    value = np.clip(32768.0 - dev * slope * 256.0, 16384.0, 49152.0)
                else:
                    value = np.clip(128.0 - dev * slope, 64.0, 192.0)
            else:
                inv = 1 / depth
                lo, hi = np.min(inv), np.max(inv)
                if hi > lo:
                    depth_norm = ((inv - lo) / (hi - lo) * 255).astype(np.uint8)
                else:
                    depth_norm = np.zeros_like(depth, dtype=np.uint8)

            if post_process and linear_mode:
                # pixels with any alpha < 1.0 in their 5x5 window take the
                # mean depth of all opaque pixels in that window.
                value = _opaque_neighbor_mean_filter(value, alpha)
            elif post_process:
                depth_norm = np.clip(
                    np.rint(_opaque_neighbor_mean_filter(depth_norm, alpha)),
                    0, 255).astype(np.uint8)

            if post_process and breast_size != -1:
                b_channel = (breast_mask / 255.0) * (10 + breast_size * 25)
                b_channel[b_channel < 7] = 0
                b_channel = b_channel.astype(np.uint8)
            else:
                b_channel = np.zeros((height, width), dtype=np.uint8)

            if linear_mode:
                if depth_encoding == "linear16":
                    v16 = np.rint(value).astype(np.uint16)
                    r_channel = (v16 >> 8).astype(np.uint8)
                    g_channel = (v16 & 0xFF).astype(np.uint8)
                else:
                    r_channel = np.rint(value).astype(np.uint8)
                    g_channel = np.zeros((height, width), dtype=np.uint8)
            else:
                g_channel = np.zeros((height, width), dtype=np.uint8)
                if post_process:
                    body_mask = alpha > 0
                    body_avg = (_get_average_intensity(depth_norm, body_mask)
                                if np.any(body_mask) else 128.0)
                    r_channel = 128 + ((depth_norm - body_avg) / depth_compression)
                    r_channel = np.clip(r_channel, 0, 255).astype(np.uint8)
                else:
                    r_channel = depth_norm

            output_image = np.stack([b_channel, g_channel, r_channel], axis=-1)
            t_post = time.perf_counter() - t0

            t0 = time.perf_counter()
            cv2.imwrite(output_path, output_image)
            if save_metric_depth:
                out_root = os.path.splitext(output_path)[0]
                cm = np.clip(np.rint(depth * 100.0), 0, 65535).astype(np.uint16)
                cv2.imwrite(out_root + "_depth_cm.png", cm)
                np.save(out_root + "_depth_m.npy", depth.astype(np.float32))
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
