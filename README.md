[⬅️ back to top repo](https://github.com/laplamgor/kantai3d)

# Kantai3D Depth Map Generator Pipeline

Generate per-ship depth maps for KanColle ship artwork, from a live game login
to finished files on disk, with two commands.

`Kantai3D` automates what used to be a four-step manual dance (browser login,
hand-copying API JSON, running a Node preloader, then a Python depth job). It
logs into DMM in a real browser, captures the ship catalogue, downloads only the
new sprites, and runs a depth-estimation + segmentation pipeline over them.

```
capture.py ──► start2.json ──► assetpaths.py ──► pipeline.py
                                                    ├─ download new CGs (HTTPS)
                                                    └─ depth_stage.py
                                                         └─► <output_dir>/*.png
```

## Requirements

* **Python 3.10+**, on **3.12** (developed there). A brand-new Python usually has
  no prebuilt torch wheels yet — pick the newest version torch actually supports.
* A GPU for the depth stage: **NVIDIA/CUDA** (Windows/Linux) or **Apple
  Silicon/MPS** (macOS). CPU works but is very slow. Developed on an RTX 4070 Ti.
* **Google Chrome** (or another Chromium-based / Playwright-managed browser) for the capture step.
* ~4 GB of free disk for the model weights (Depth Pro 2 H+ is 3.5 GB in the
  torch cache, plus ~95 MB of YOLO weights in `./checkpoints`; downloaded
  automatically on first depth run — see [Model weights](#model-weights)).
* A DMM account to play KanColle. A dummy account without any 2FA is recommended.

## Install

Only torch needs a manual choice; everything else is one command. Apple's
`depth_pro_2` is **not published to PyPI** — `requirements.txt` installs it
from GitHub source, so there is no separate step for it (on Windows too).

**1. Create a venv (Python 3.12):**

```bash
python3.12 -m venv .venv
source .venv/bin/activate                 # Windows (PowerShell): .venv\Scripts\Activate.ps1
```

**2. Install torch from the index that matches your GPU:**

```bash
# NVIDIA (Windows/Linux) — match your driver, e.g. CUDA 12.8 / RTX 40-series:
pip install torch==2.7.0 torchvision --index-url https://download.pytorch.org/whl/cu128

# Apple Silicon (macOS) — the default wheel includes the Metal/MPS backend:
pip install torch torchvision
```

**3. Install the rest (this pulls `depth_pro_2` from GitHub):**

```bash
pip install -r requirements.txt
```

> **Do not** install torch from `requirements.txt` blindly — on an NVIDIA box it
> may replace a working CUDA build. Keep torch pinned to the index above. (On
> macOS the default wheel is already correct, so step 2 is enough.)

`capture.py` drives your **system-installed Google Chrome** (Playwright's
`channel="chrome"`), so there is no separate browser download step. Any
Chromium-based browser works: to use Microsoft Edge instead, change the
`channel` in `capture.py` to `"msedge"`. To use a browser Playwright manages
instead, set `channel` to `"chromium"`, `"firefox"`, or `"webkit"` and run
`python -m playwright install chromium`.

## Configuration

Copy the template and edit the output location:

```powershell
copy config.example.json config.json
```

```json
{
  "output_dir": "./your_output_folder",

  "post_process_depth": false
}
```

If `config.json` is missing or unreadable, `output_dir` falls back to `./output`.
`config.json` is git-ignored.

The estimator is fixed to **Depth Pro 2 H+**, at the input's native resolution
in bf16. The smaller presets were not good enough on this artwork to keep as
options.

`post_process_depth` keeps the legacy editor depth styling (body-relative
offset from the source alpha mask, /4 depth compression). It is **off** by
default: the depth stage emits the raw normalised inverse depth, and the
styling is applied only when you ask for it.

Depth is always stored as a 16-bit value split across **R (high byte) and G
(low byte)**: R alone is the 8-bit map, and `R*256 + G` recovers the full
value. That is the web-safe form — browsers decode 16-bit PNGs to 8 bits, but
two 8-bit bytes survive. `depth_scale` is the target levels per metre at 8-bit
scale (default 40).

`depth_compression` divides that slope (default 1 = no extra compression; `/5`
flattens it fivefold). The same slope applies to every image, so one metre of
depth is one fixed number of colour levels throughout the catalogue.

`fov_k` is the canonical field of view, `f_px / height` (default 1.15; height, not width, so portrait and landscape canvases encode the same depth per metre, see ADR-0003). DP2's own
focal estimate is rescaled to this, so every sprite is treated as if shot with
the same virtual camera. `0` keeps DP2's estimate and its per-image scale noise.

`height_min` / `height_max` bound the implied physical height of a full
character (default 0.5..2.5 m). The implied height is `median_z * pixel_height
/ f_ref`; outside the band the whole depth map is rescaled to the nearest bound.

`supersample_scale` / `supersample_max_dim` upscale smaller inputs before DP2
inference (`INTER_CUBIC`, default `1.5×`, capped so the longest side does not
exceed `1600` px for 12 GB VRAM safety) and downsample the raw metric depth map
back to native size with `INTER_AREA`. This suppresses ViT patch-grid ripple on
thin rods/barrels at near-zero runtime cost. Set `supersample_scale` to `1.0`
to disable.

`save_metric_depth` also writes `<stem>_depth_cm.png` (uint16, centimetres)
and `<stem>_depth_m.npy` (float32, metres) beside each output. Use this when
you need exact distances; the 8-bit colour PNG cannot carry them.

## Usage

```powershell
# 1. Log in to DMM and capture the ship catalogue.
#    Your credentials are autofilled; the region gate is bypassed automatically.
python capture.py

# 2. Download new sprites and generate their depth maps.
python pipeline.py
```

Both stages **skip work that already exists**, so an interrupted run resumes
cleanly:

* `pipeline.py` skips any ship whose depth map is already in `output_dir`.
* It also skips downloading a sprite that is already in `input/` (e.g. left
  over from a run that was interrupted before the depth stage).

Model weights are fetched **only when there is actually something to render**,
so a run with no new artwork never pulls model weights.

### Credentials

`capture.py` autofills the login form. Provide credentials one of two ways:

* Environment variables `KC_DMM_USER` / `KC_DMM_PASS`, or
* a `credentials.json` next to the script (see `credentials.example.json`):

  ```json
  { "user": "you@example.com", "pass": "hunter2" }
  ```

If neither is present, the browser stays open and you log in by hand.
`credentials.json` is git-ignored — never commit it.

## Files

| file | purpose |
|------|---------|
| `capture.py`     | Opens Chrome, autofills the DMM login, bypasses the region gate, and saves `start2.json` by passively watching for the `api_start2/getData` response. |
| `assetpaths.py`  | Derives ship CG server paths and local file names (full + full_dmg) from `start2.json`. |
| `pipeline.py`    | Entry point: reads `start2.json`, downloads only missing sprites, runs the depth stage, fetches weights on demand. |
| `depth_stage.py` | The DepthPro + YOLO (breast) + OpenCV pipeline. Importable, no side effects. |
| `config.example.json`      | Template for machine-specific settings. |
| `credentials.example.json` | Template for DMM credentials. |
| `requirements.txt`         | Python dependencies (torch pinned separately). |

## Model weights

Depth Pro 2 weights are downloaded into the torch hub cache on first use; the
YOLO weights into `./checkpoints`. Sources and licences:

| file | model | source | licence |
|------|-------|--------|---------|
| `BreastSeg.pt` | **Anzhc Breasts Seg v1 1024m** | [Anzhc/Anzhcs_YOLOs](https://huggingface.co/Anzhc/Anzhcs_YOLOs) | see model card |
| `BreastSize.pt`| **Anzhcs Breast size det cls v8 640 y11m** | [Anzhc/Anzhcs_YOLOs](https://huggingface.co/Anzhc/Anzhcs_YOLOs) | see model card |

Depth Pro 2 supplies the depth estimation. The YOLO breast models steer one
per-pixel refinement in the output: a blurred breast mask/size for the blue
channel. They are skipped entirely when `post_process_depth` is false, which
makes the depth stage much faster.

Depth Pro 2 weights are downloaded from Apple's CDN into the torch hub cache on
first use: S 97 MB, B 386 MB, L 1.3 GB, H+ 3.5 GB, plus a 94 MB field-of-view
estimator.

Cite the upstream work if you build on this:

* **Depth Pro** — Bochkovskii et al., *Depth Pro: Sharp Monocular Metric Depth
  in Less than a Second*, ICLR 2025 ([arXiv:2410.02073](https://arxiv.org/abs/2410.02073)).
* **YOLO** — Ultralytics ([github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)).

## How it works

### Capture

DMM region-gates the *play page* before any game asset is requested, so a plain
proxy bypass is not enough. `capture.py` uses the same trick as the GotoBrowser
Android client ([`WebViewManager.runLoginLogoutScript`](https://github.com/antest1/GotoBrowser)):

1. Open `https://play.games.dmm.com/game/kancolle`.
2. If redirected to `special.dmm.com/not-available-in-your-region`, set DMM's
   domestic marker cookies for `.dmm.com` (`ckcy=1`,
   `ckcy_remedied_check="ec_mrnhbtk"`).
3. Navigate back to the play page — the gate is gone.

The script then autofills the login form and passively watches network traffic
for the `api_start2/getData` response. It never replays an auth request itself,
so there is nothing for DMM's bot detection to latch onto and nothing that
breaks when their token handling changes.

### Download

* The sprite server is behind **CloudFront**: a bare IP or `http://` returns a
  `301`. Always use `https://<world>.kancolle-server.com/...`. The default world
  is `w01y` (World 1); change `KC_WORLD` in `pipeline.py`.
* Downloads work over a **plain direct connection** — no proxy or VPN needed.
* **No cookies or tokens** are required for sprites (`HTTP 200 image/png` with
  no headers). Assets are identical for every player, so any world server works.
* The hash/path scheme in `assetpaths.py` is verified against real server
  responses (e.g. ship 1 →
  `0001_5865_snohitatusbk_v54.png`). A sprite's `?version=` query acts as a
  cache-buster; the `_v<ver>` suffix in the local name is our own
  disambiguation so a re-rendered CG does not overwrite its predecessor.

### Depth

Before inference, the sprite is alpha-composited over a synthetic studio
backdrop: a black rectangle covering the central 12.5 % of the canvas, with a
radial gradient out to 50 % grey at the image edges. DP2 receives RGB only
(alpha is not an input); the source alpha is still used for every mask.

The output is a BGR PNG per sprite, with depth stored as 16 bits split across
R (high byte) and G (low byte): `v16 = R*256 + G`. `v16` starts as a centred
linear depth (median at 32768, slope `depth_scale / depth_compression` levels
per metre) and is then tone-mapped: identity in the middle **25–75 %**
(16384–49152) and smooth shoulders in **0–25 %** and **75–100 %**; no range is
left unused. The exact `0` is reserved as the background sentinel (real depth is
floored at 1), so the far background stays zero. B is `0` unless `post_process_depth` is
enabled, in which case it carries the blurred breast mask.

## Notes

* `capture.py` runs a visible browser; you may need to solve a captcha by hand.
  Only the region gate and the login form are automated.
* Ships in `IGNORED_IDS` (`assetpaths.py`) are skipped — they have no usable CG.
* This project is unaffiliated with DMM, C2, or Kadokawa. It automates a
  personal account's own login and downloads publicly served game assets.
