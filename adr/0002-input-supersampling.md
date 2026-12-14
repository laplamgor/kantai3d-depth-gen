# ADR-0002: Capped 1.5x input supersampling for Depth Pro 2 inference

- **Status:** Accepted
- **Date:** 2026-12-14
- **Keywords:** supersampling, depth-pro-2, ripple, thin-rods, vram, resize
- **Touches:** `depth_stage.py` (`run`), `pipeline.py`, `config.example.json`, `README.md`

## Context

Even with `_foreground_edge_filter` smoothing thin appendages (`<= 5 px` wide),
medium-thin straight elements (`6–8 px` wide, such as twin main-gun barrels on
`0622_4453_pwekirjjthqi_v73.png`) fall inside `thick_core` (`d_opaque > 3.0`)
and retain Depth Pro 2's raw ~10–14 px ViT patch-grid depth ripple. Under
perpendicular camera tilt, those barrels visibly wave up and down.

## Decision

Upscale smaller RGB inputs with `cv2.INTER_CUBIC` before calling `model.infer()`
by `ss = min(supersample_scale, supersample_max_dim / max(H, W))` (defaults:
`supersample_scale = 1.5`, `supersample_max_dim = 1600`, active only when
`max(H, W) < supersample_max_dim`), rescale `f_px` by `ss` when present,
sanitize non-finite values before resizing, and downsample the raw metric depth
map back to native `(W, H)` with `cv2.INTER_AREA`.

`2.0×` supersampling is rejected: it is 6× slower, reaches ~9.8 GB peak VRAM on
a median sprite (risking OOM on wider sprites on the 12 GB RTX 4070 Ti), and
produced worse top-barrel ripple than `1.5×`.

## Evidence

Measured on `0622_4453_pwekirjjthqi_v73.png` (`902×1046`) on RTX 4070 Ti
(12 GB VRAM), linear-fit residual along the right twin turret barrels:

| scale | DP2 input size | inference time | peak VRAM | top barrel (`std` / `ptp`) | bottom barrel (`std` / `ptp`) |
|---|---|---|---|---|---|
| `1.0×` | `902×1046` | 746 ms | 5.33 GB | `0.00464` / `0.0203` | `0.00484` / `0.0231` |
| **`1.5×`** | **`1353×1569`** | **744 ms** | **7.07 GB** | **`0.00086` / `0.0033` (6.2× cleaner)** | **`0.00227` / `0.0084` (2.7× cleaner)** |
| `2.0×` | `1804×2092` | 4,639 ms | 9.79 GB | `0.00276` / `0.0095` | `0.00223` / `0.0089` |

Across all 1,739 sprites in `input/`, `max(H, W)` has median `1017 px`, p75
`1154 px`, p95 `1320 px`, and max `1654 px`. Capping at `1600 px` gives nearly
the entire catalogue `1.4×–1.5×` supersampling inside DP2's `~1536–1600 px`
sweet spot while keeping peak VRAM safely below 12 GB.

## Consequences

- Thin/medium rods (`6–8 px` wide) are substantially straighter without
  increasing edge erosion or blurring interior detail.
- Runtime on typical sprites is unchanged (~750 ms) and worst-case VRAM stays
  well within the 12 GB GPU budget.
- Can be disabled by setting `"supersample_scale": 1.0` in `config.json`.
