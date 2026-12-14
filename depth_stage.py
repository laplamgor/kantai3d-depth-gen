"""Depth generation stage: Depth Pro 2 + YOLO (breast) + OpenCV.

This is the logic from the original kantai3d-depth-gen/run.py, refactored so
it can be *imported* (no module-level side effects). pipeline.py calls ``run()``.

Weight paths default to ./checkpoints; pass ``checkpoint_dir`` to override.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

# Reduce CUDA allocator fragmentation before torch initialises.  The 12 GB card
# otherwise grows its reserved pool towards the limit and starts paging.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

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


def _soft_clip(value, limit=65535.0):
    """Tone curve: unused margins, exponential shoulders, linear middle.

    Output zones of the full 16-bit range:
      0–12.5 %   unused (except the exact 0 background sentinel)
      12.5–37.5 % exponential lower shoulder
      37.5–62.5 % linear (identity)
      62.5–87.5 % exponential upper shoulder
      87.5–100 %  unused

    The shoulders are C1 at both ends, so they join the linear middle without
    a cliff and flatten to zero slope at the unused margins.
    """
    v = value.astype(np.float32, copy=True)
    lo = limit * 0.125
    lin0 = limit * 0.375
    lin1 = limit * 0.625
    hi = limit * 0.875
    bg = v == 0.0

    m = (v >= lo) & (v < lin0)
    if np.any(m):
        t = (v[m] - lo) / (lin0 - lo)
        v[m] = lo + (lin0 - lo) * (t * t * (2.0 - t))

    m = (v > lin1) & (v <= hi)
    if np.any(m):
        u = (v[m] - lin1) / (hi - lin1)
        v[m] = lin1 + (hi - lin1) * (u + u * u - u * u * u)

    v[v < lo] = lo
    v[v > hi] = hi
    v[bg] = 0.0
    return v


def _foreground_edge_filter(value, alpha, erode=3.0, bleed=1,
                            thin_smooth_iters=80, smooth_iters=4,
                            median_size=3):
    """Strip the 2 px backdrop-contaminated rim and smooth thin appendages.

    Depth Pro 2's backdrop contamination sits in the outermost ~2 px of opaque
    pixels (``d_opaque <= 2.5``), while thin rods/strands narrower than ~5 px
    (gun barrels, antennas, hair tips) also suffer ~8-16 px ViT patch-grid
    ripple.

    Steps (all in float32, restricted to the sprite ROI):
      1. Erode solid opaque pixels (``alpha >= 250``) inward by ``erode`` px
         (default ``3.0``, which removes the 2-3 px contaminated rim on thick
         bodies while keeping 4-5 px thin rods out of ``thick_core``), and
         denoise the 1-2 px boundary ring of ``thick_core`` with a masked
         median strictly over ``thick_core``.
      2. Separate the thin 2 px thick-body rim (initialized from nearest
         ``thick_core``) from true thin appendages (``d_to_core > erode + 1``
         or detached islands), keeping raw DP2 depth on thin appendages only
         where it does not dip below ``nearest_thick_core - 2 * 256``.
      3. Run ``thin_smooth_iters`` passes of masked 3x3 box diffusion **only**
         on thin appendages (leaving ``thick_core`` and thick-body rims sharp
         and unblurred, and never crossing a 1 px transparent gap).
      4. Extrapolate the cleaned ``opaque`` depth across the AA fringe (and any
         optional ``bleed`` px outside band) via
         ``cv2.distanceTransformWithLabels``, apply ``smooth_iters`` light
         masked 3x3 Gaussian passes to the 2 px rim + AA fringe, and zero
         everything beyond ``sprite | bleed``.
    """
    v = value.astype(np.float32, copy=False)
    sprite = alpha > 0
    h, w = alpha.shape
    out = np.zeros((h, w), dtype=np.float32)
    if not np.any(sprite):
        return out

    ys_s, xs_s = np.nonzero(sprite)
    margin = max(int(np.ceil(erode)), int(bleed)) + int(smooth_iters) + 4
    y0 = max(0, int(ys_s.min()) - margin)
    y1 = min(h, int(ys_s.max()) + margin + 1)
    x0 = max(0, int(xs_s.min()) - margin)
    x1 = min(w, int(xs_s.max()) + margin + 1)

    v_roi = v[y0:y1, x0:x1]
    a_roi = alpha[y0:y1, x0:x1]
    spr = a_roi > 0
    rh, rw = a_roi.shape

    opaque = a_roi >= 250
    if not np.any(opaque):
        thr = max(1, int(a_roi.max() * 0.8))
        opaque = a_roi >= thr

    d_opaque = cv2.distanceTransform(opaque.astype(np.uint8), cv2.DIST_L2, 5)
    thick_core = d_opaque > float(erode)

    # 1. Denoise only the 1-2 px boundary ring of `thick_core`.
    solid = v_roi.copy()
    if median_size >= 3 and np.any(thick_core):
        d_core_in = cv2.distanceTransform(
            thick_core.astype(np.uint8), cv2.DIST_L2, 5)
        near = thick_core & (d_core_in <= 2.0)
        ys, xs = np.nonzero(near)
        if len(ys):
            k = median_size // 2
            offs = [(dy, dx)
                    for dy in range(-k, k + 1)
                    for dx in range(-k, k + 1)]
            vals = np.empty((len(offs), len(ys)), dtype=np.float32)
            cnt = np.zeros(len(ys), dtype=np.int16)
            for i, (dy, dx) in enumerate(offs):
                yy = np.clip(ys + dy, 0, rh - 1)
                xx = np.clip(xs + dx, 0, rw - 1)
                m = thick_core[yy, xx]
                vals[i] = np.where(m, v_roi[yy, xx], np.nan)
                cnt += m
            med = np.nanmedian(vals, axis=0)
            dense = cnt >= (len(offs) + 1) // 2
            solid[ys[dense], xs[dense]] = med[dense]

    # 2. Separate the 2 px thick-body rim from true thin appendages.
    if np.any(thick_core):
        d_to_core, core_lbl = cv2.distanceTransformWithLabels(
            (~thick_core).astype(np.uint8), cv2.DIST_L2, 5,
            labelType=cv2.DIST_LABEL_PIXEL)
        tc_labels = core_lbl[thick_core]
        tc_lut = np.zeros(int(tc_labels.max()) + 1, dtype=np.float32)
        tc_lut[tc_labels] = solid[thick_core]
        nearest_tc = tc_lut[core_lbl]

        num_cc, cc_map = cv2.connectedComponents(opaque.astype(np.uint8))
        cc_has_core = np.zeros(num_cc, dtype=bool)
        cc_has_core[cc_map[thick_core]] = True
        detached = opaque & (~cc_has_core[cc_map])

        thin_zone = opaque & ((d_to_core > float(erode) + 1.0) | detached)
        not_backdrop = v_roi >= (nearest_tc - 2.0 * 256.0)
        use_raw_thin = detached | (thin_zone & not_backdrop)

        cur_op = np.where(
            thick_core, solid,
            np.where(use_raw_thin, v_roi,
                     np.where(opaque, nearest_tc, np.float32(0.0))))
        relax_thin = thin_zone
    else:
        cur_op = np.where(opaque, v_roi, np.float32(0.0))
        relax_thin = opaque

    # 3. Geodesic 3x3 box diffusion strictly on `relax_thin` (typically <1% of
    #    pixels): removes ViT patch-grid ripple on thin rods without touching
    #    `thick_core` or thick-body rims, and never jumps transparent gaps.
    if thin_smooth_iters > 0 and np.any(relax_thin):
        ry, rx = np.nonzero(relax_thin)
        nbr_y, nbr_x, nbr_m = [], [], []
        w_cnt = np.zeros(len(ry), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy = ry + dy
                xx = rx + dx
                ok = (yy >= 0) & (yy < rh) & (xx >= 0) & (xx < rw)
                yyc = np.clip(yy, 0, rh - 1)
                xxc = np.clip(xx, 0, rw - 1)
                m = ok & opaque[yyc, xxc]
                nbr_y.append(yyc)
                nbr_x.append(xxc)
                nbr_m.append(m)
                w_cnt += m
        inv_cnt = np.zeros_like(w_cnt)
        np.divide(1.0, w_cnt, out=inv_cnt, where=w_cnt > 0.0)
        for _ in range(thin_smooth_iters):
            acc = np.zeros(len(ry), dtype=np.float32)
            for yyc, xxc, m in zip(nbr_y, nbr_x, nbr_m):
                acc += np.where(m, cur_op[yyc, xxc], np.float32(0.0))
            cur_op[ry, rx] = acc * inv_cnt

    # 4. Extrapolate cleaned `opaque` depth across AA fringe (+ optional bleed)
    #    and lightly smooth only the 2 px rim + AA fringe.
    _, op_lbl = cv2.distanceTransformWithLabels(
        (~opaque).astype(np.uint8), cv2.DIST_L2, 5,
        labelType=cv2.DIST_LABEL_PIXEL)
    op_labels = op_lbl[opaque]
    op_lut = np.zeros(int(op_labels.max()) + 1, dtype=np.float32)
    op_lut[op_labels] = cur_op[opaque]
    filled = op_lut[op_lbl]

    if bleed > 0:
        d_out = cv2.distanceTransform((~spr).astype(np.uint8), cv2.DIST_L2, 5)
        band = spr | (d_out <= float(bleed))
    else:
        band = spr

    outer_fill = (band & (~thick_core) & (~relax_thin)
                  if np.any(thick_core) else (band & (~opaque)))
    cur = np.where(opaque, cur_op, np.where(band, filled, np.float32(0.0)))

    if smooth_iters > 0 and np.any(outer_fill):
        oy, ox = np.nonzero(outer_fill)
        w_band = band.astype(np.float32)
        w_sum = cv2.GaussianBlur(
            w_band, (3, 3), 0, borderType=cv2.BORDER_CONSTANT)
        inv_w = np.zeros_like(w_sum)
        np.divide(1.0, w_sum, out=inv_w, where=w_sum > 1e-6)
        inv_w_o = inv_w[oy, ox]
        num_buf = np.empty_like(cur)
        for _ in range(smooth_iters):
            cv2.GaussianBlur(
                cur, (3, 3), 0, dst=num_buf, borderType=cv2.BORDER_CONSTANT)
            cur[oy, ox] = num_buf[oy, ox] * inv_w_o

    out[y0:y1, x0:x1] = np.where(band, cur, np.float32(0.0))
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


def _compress_low_density_gaps(depth, valid, max_width=0.25, max_frac=0.02,
                               max_iters=20):
    """Squeeze wide, low-density depth valleys.

    Repeat: find the widest interval longer than ``max_width`` that contains
    fewer than ``max_frac`` of the visible pixels, compress it linearly to
    ``max_width``, and shift everything above it down by the removed length.
    Order and continuity are preserved; dense clusters are untouched.
    """
    d = depth.astype(np.float32).copy()
    vals = d[valid]
    vals = vals[np.isfinite(vals)]
    if vals.size < 100:
        return d

    for _ in range(max_iters):
        v = np.sort(vals)
        n = v.size
        k = int(np.floor(max_frac * n)) - 1
        if k < 1:
            break
        widths = v[k:] - v[:-k]
        i = int(np.argmax(widths))
        if widths[i] <= max_width:
            break
        a = float(v[i])
        b = float(v[i + k])
        lo = int(np.searchsorted(v, a, "left"))
        hi = int(np.searchsorted(v, b, "right"))
        while hi - lo >= max_frac * n and k > 1:
            k -= 1
            b = float(v[i + k])
            hi = int(np.searchsorted(v, b, "right"))
        if hi - lo >= max_frac * n or b - a <= max_width:
            break
        ratio = max_width / (b - a)
        inside = (d >= a) & (d <= b)
        d[inside] = a + (d[inside] - a) * ratio
        d[d > b] -= (b - a) - max_width
        vals = d[valid]
        vals = vals[np.isfinite(vals)]
    return d


def _make_backdrop(h, w):
    """Synthetic studio backdrop for the DP2 input.

    A black rectangle covering the central 12.5 % of width/height, with a
    radial gradient from that rectangle out to 10 % grey at the image edges.
    It gives DP2 a plausible, depth-continuous background instead of a flat
    cutout.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    hw, hh = w * 0.0625, h * 0.0625
    dx = np.maximum(np.abs(xx - cx) - hw, 0) / max(cx - hw, 1)
    dy = np.maximum(np.abs(yy - cy) - hh, 0) / max(cy - hh, 1)
    t = np.clip(np.sqrt(dx * dx + dy * dy), 0, 1)
    g = (25.0 * t).astype(np.uint8)
    return np.dstack([g, g, g])


def _load_rgb_for_depth(path):
    """RGB for DP2: sprite alpha-composited over the synthetic backdrop.

    The original alpha still drives every mask, and the uncomposited BGR is
    returned for the breast models so their input does not change.
    """
    from PIL import ExifTags, Image, ImageOps
    from depth_pro_2.utils import fpx_from_f35

    img = Image.open(path)
    exif = img.getexif().get_ifd(ExifTags.IFD.Exif)
    f_35mm = exif.get(ExifTags.Base.FocalLengthIn35mmFilm)
    ImageOps.exif_transpose(img, in_place=True)

    rgba = np.array(img.convert("RGBA"))
    alpha = rgba[..., 3]
    a = alpha[..., None].astype(np.float32) / 255.0
    bg = _make_backdrop(rgba.shape[0], rgba.shape[1])
    rgb = (rgba[..., :3].astype(np.float32) * a
           + bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    raw_bgr = np.ascontiguousarray(rgba[..., :3][:, :, ::-1])

    f_px = None
    if f_35mm is not None and float(f_35mm) > 0:
        f_px = fpx_from_f35(rgba.shape[1], rgba.shape[0], float(f_35mm))
    return rgb, alpha, f_px, raw_bgr


def run(input_dir, output_dir, checkpoint_dir=None, only_files=None,
        post_process=False, save_metric_depth=False,
        depth_scale=40.0, depth_compression=1.0, fov_k=1.15,
        height_min=0.5, height_max=2.5,
        supersample_scale=1.5, supersample_max_dim=1600):
    """Generate depth maps for every *.png in input_dir into output_dir.

    ``checkpoint_dir``: folder holding the YOLO .pt weights.
    ``only_files``: optional iterable of file names to process (relative to
    input_dir). When given, the folder listing is skipped -- pipeline.py
    passes the exact new files it just downloaded.
    ``post_process``: apply the silhouette fill and breast mask.
    ``depth_scale``: levels per metre at 8-bit scale (default 40).
    ``depth_compression``: extra divisor on that slope (default 1).
    ``fov_k``: canonical field of view as ``f_px / height`` (default 1.15, ADR-0003).
    DP2's own focal estimate is rescaled to this, so every sprite is encoded
    as if shot with the same virtual camera.  Set 0 to keep DP2's estimate.
    ``height_min`` / ``height_max``: plausible physical height of a full
    character in metres (default 0.5..2.5).  The implied height is derived
    from the canonical focal length and the sprite's pixel height; if it falls
    outside the band the whole depth map is rescaled to the nearest bound.
    ``supersample_scale`` / ``supersample_max_dim``: upscale smaller inputs
    before DP2 inference (bicubic) up to ``supersample_scale`` (default 1.5),
    capped so the longest side does not exceed ``supersample_max_dim``
    (default 1600, keeping peak VRAM well under 12 GB), then downsample the raw
    depth map back to native resolution with ``INTER_AREA``.  Set
    ``supersample_scale=1.0`` to disable.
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

    todo = []
    for f in files:
        if os.path.exists(os.path.join(output_dir, f)):
            print(f"Skipping {f}: output exists")
        else:
            todo.append(f)

    def infer_one(image_file, idx):
        if device.type == "cuda":
            if device.index is not None:
                torch.cuda.set_device(device)
            # Start each image from the model baseline instead of the peak of
            # the previous ones.  Clearing at the end of an image is too late:
            # the next inference has already re-reserved the pool.
            torch.cuda.empty_cache()
            if idx % 20 == 0:
                alloc = torch.cuda.memory_allocated() / 2**30
                resv = torch.cuda.memory_reserved() / 2**30
                print(f"  cuda mem @{idx}: allocated {alloc:.2f} GB, "
                      f"reserved {resv:.2f} GB")
        try:
            t0 = time.perf_counter()
            rgb, alpha, f_px, raw_bgr = _load_rgb_for_depth(
                os.path.join(input_dir, image_file))
            t_read = time.perf_counter() - t0

            t0 = time.perf_counter()
            breast_size = -1
            breast_mask = None
            if post_process:
                breast_size = _detect_breast_size(breast_size_model, raw_bgr)
                if breast_size != -1:
                    breast_mask = _fast_box_blur_integral(
                        _perform_segmentation(breast_seg_model, raw_bgr), 41)
            _sync(device)
            t_breast = time.perf_counter() - t0

            t0 = time.perf_counter()
            orig_h, orig_w = rgb.shape[:2]
            ss = 1.0
            if (supersample_scale > 1.0
                    and max(orig_h, orig_w) < supersample_max_dim):
                ss = min(float(supersample_scale),
                         float(supersample_max_dim) / float(max(orig_h, orig_w)))
            if ss > 1.01:
                ss_w = int(round(orig_w * ss))
                ss_h = int(round(orig_h * ss))
                rgb_infer = cv2.resize(
                    rgb, (ss_w, ss_h), interpolation=cv2.INTER_CUBIC)
                f_px_infer = f_px * ss if f_px is not None else None
            else:
                rgb_infer = rgb
                f_px_infer = f_px

            prediction = model.infer(transform(rgb_infer), f_px=f_px_infer)
            depth = prediction["depth"].float().cpu().numpy()
            if fov_k > 0:
                f_est = prediction.get("focallength_px")
                if f_est and np.isfinite(float(f_est)):
                    f_ref = fov_k * float(rgb_infer.shape[0])
                    depth = depth * (f_ref / float(f_est))
            del prediction

            # Sanitize any non-finite pixels before downsampling so a single
            # inf/NaN cannot bleed into neighboring pixels via INTER_AREA.
            if ss > 1.01:
                bad_ss = ~np.isfinite(depth)
                if bad_ss.any():
                    good_ss = np.isfinite(depth)
                    fill_ss = float(np.median(depth[good_ss])) if good_ss.any() else 1.0
                    depth = depth.copy()
                    depth[bad_ss] = fill_ss
                depth = cv2.resize(
                    depth, (orig_w, orig_h), interpolation=cv2.INTER_AREA)

            # DP2 can return inf/NaN for sky or degenerate regions.  Replace
            # them with the median of the finite visible pixels so the
            # percentile/centre/encode chain stays finite.
            bad = ~np.isfinite(depth)
            if bad.any():
                good = np.isfinite(depth) & (alpha > 0)
                if not good.any():
                    good = np.isfinite(depth)
                fill = float(np.median(depth[good])) if good.any() else 1.0
                depth = depth.copy()
                depth[bad] = fill
                print(f"  ! {image_file}: {int(bad.sum())} non-finite depth "
                      f"pixel(s) filled with {fill:.2f} m")
            _sync(device)
            t_depth = time.perf_counter() - t0

            return {"file": image_file, "depth": depth, "alpha": alpha,
                    "breast_size": breast_size, "breast_mask": breast_mask,
                    "t_read": t_read, "t_depth": t_depth,
                    "t_breast": t_breast, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"file": image_file,
                    "error": f"{type(exc).__name__}: {exc}"}

    def post_one(res):
        image_file = res["file"]
        if res.get("error"):
            print(f"Error processing {image_file}: {res['error']}")
            return
        output_path = os.path.join(output_dir, image_file)
        try:
            t0 = time.perf_counter()
            depth = res["depth"]
            alpha = res["alpha"]
            breast_size = res["breast_size"]
            breast_mask = res["breast_mask"]

            # A full character should be 0.5..2.5 m tall.  The implied height
            # comes from the canonical focal length and the sprite's pixel
            # height; anything outside is rescaled to the nearest bound.
            if height_max > height_min:
                vis = alpha > 0
                if np.any(vis):
                    rows = np.nonzero(vis.any(axis=1))[0]
                    bbox_h = float(rows[-1] - rows[0] + 1)
                    f_ref = fov_k * float(depth.shape[0]) if fov_k > 0 else 0.0
                    z_med = float(np.median(depth[vis]))
                    if bbox_h > 0 and f_ref > 0 and z_med > 0:
                        h_est = z_med * bbox_h / f_ref
                        h_cap = min(max(h_est, height_min), height_max)
                        if h_cap != h_est:
                            depth = depth * (h_cap / h_est)
                            print(f"  ! {image_file}: implied height "
                                  f"{h_est:.2f} m -> {h_cap:.2f} m")

            height, width = depth.shape
            # Squeeze wide low-density valleys before centring, so a far
            # backpack cluster cannot leave a 2 m hole in the depth histogram.
            depth = _compress_low_density_gaps(depth, alpha > 0)
            valid = alpha > 0
            vals = depth[valid] if np.any(valid) else depth.ravel()
            lo, hi = (float(x) for x in np.percentile(vals, [0.5, 99.5]))
            clipped = np.clip(depth, lo, hi)
            core = clipped[valid] if np.any(valid) else clipped.ravel()
            # Median, not mean: extreme/noisy pixels (or filled infinities)
            # must not drag the subject away from 128.
            center = float(np.median(core))
            dev = clipped - center
            slope = depth_scale / max(depth_compression, 1e-6)
            # 16-bit units: 32768 is the 8-bit 128 level.
            value = 32768.0 - dev * slope * 256.0

            if post_process:
                value = _foreground_edge_filter(value, alpha)

            over = int(np.count_nonzero(
                (value > 0.0) & ((value < 24576.0) | (value > 40960.0))))
            if over:
                print(f"  ! {image_file}: {over} px in the tone shoulders "
                      f"(outside the linear 37.5..62.5% zone)")
            value = _soft_clip(value)

            if post_process and breast_size != -1:
                b_channel = (breast_mask / 255.0) * (10 + breast_size * 25)
                b_channel[b_channel < 7] = 0
                b_channel = b_channel.astype(np.uint8)
            else:
                b_channel = np.zeros((height, width), dtype=np.uint8)

            v16 = np.rint(value).astype(np.uint16)
            r_channel = (v16 >> 8).astype(np.uint8)
            g_channel = (v16 & 0xFF).astype(np.uint8)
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

            total = (res["t_read"] + res["t_depth"] + res["t_breast"]
                     + t_post + t_write)
            print(f"Saved {output_path} (depth={res['t_depth'] * 1000:.0f}ms, "
                  f"breast={res['t_breast'] * 1000:.0f}ms, "
                  f"read={res['t_read'] * 1000:.0f}ms, "
                  f"post={t_post * 1000:.0f}ms, "
                  f"write={t_write * 1000:.0f}ms, total={total * 1000:.0f}ms)")
        except Exception as exc:  # noqa: BLE001
            print(f"Error processing {image_file}: {exc}")

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = None
        for i, name in enumerate(todo):
            if fut is None:
                fut = pool.submit(infer_one, name, i)
            res = fut.result()
            nxt = i + 1
            fut = (pool.submit(infer_one, todo[nxt], nxt)
                   if nxt < len(todo) else None)
            post_one(res)

    print("Depth stage complete!")
