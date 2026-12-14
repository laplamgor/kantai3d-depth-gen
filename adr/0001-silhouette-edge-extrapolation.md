# ADR-0001: Replace 3x3 2nd-highest edge filter with eroded Voronoi extrapolation + harmonic smoothing

- **Status:** Accepted
- **Date:** 2026-12-14
- **Keywords:** silhouette, edge-filter, pom, cliff, voronoi, distance-transform, post-process
- **Touches:** `depth_stage.py` (`_foreground_edge_filter`), `z:\repo\kantai3d-online-editor\js\main.js` (`displacementFrag`)

## Context

Under extreme camera tilt, the POM shader stretched the 1 px dark anime outline
along the vertical depth cliff between the foreground sprite and the transparent
background (`depth = 0`). The previous `_foreground_edge_filter` tried to flatten
edges by running a 3×3 median on opaque pixels and copying the second-highest
`alpha > 0` value in a 3×3 window across `inner=2` and `bleed=3` with a
`falloff=16*256` ramp.

Inspection of `0622_4453_pwekirjjthqi_v73.png` revealed four defects:
1. With `kernel_size=3` (radius 1) and `masked` limited to `alpha > 0`, pixels at
   `d_out ∈ (√2, 3]` had zero valid neighbors (`cnt == 0`) and silently retained
   raw DP2 backdrop depth instead of bleeding foreground depth.
2. Anti-aliased rim pixels (`0 < alpha < 255`) were not denoised and carried
   backdrop-blended (too-far) depth from DP2 into the 3×3 lookup.
3. A single 3×3 window (`inner=2`) could not reach past DP2's 2–5 px silhouette
   roll-off.
4. Order-statistic (2nd-highest) dilation amplified positive noise spikes and
   created cross-part bleeding.

## Decision

Replace `_foreground_edge_filter` with a targeted four-stage float32 ROI filter:
1. Build `thick_core` by eroding `alpha >= 250` inward by `erode=3.0` px (midpoint
   between `2.5` which left slight dark-outline roll-off and `4.0` which
   over-flattened edges; still keeps 4–5 px thin rods out of `thick_core`).
   Denoise only its 1–2 px boundary ring with a masked 3×3 median over
   `thick_core`.
2. Separate the 3 px thick-body rim (initialized from `nearest_thick_core`) from
   true thin appendages (`d_to_core > erode + 1` or detached islands), keeping
   raw DP2 depth on thin appendages only where `v >= nearest_thick_core - 2 * 256`.
3. Run `thin_smooth_iters=80` passes of sparse 3×3 box diffusion **only** on
   `thin_zone` (~0.4% of pixels — gun barrels, antennas, hair tips), leaving
   `thick_core` and thick-body rims crisp and unblurred and never crossing a
   1 px transparent gap.
4. Extrapolate the cleaned `opaque` depth across the anti-aliased fringe
   (`alpha > 0`) and a minimal 1 px flat bleed (`bleed=1`), apply 4 light masked
   3×3 Gaussian passes to the 3 px rim + AA fringe + 1 px bleed, and zero
   everything beyond `sprite | bleed`.

On the shader side (`kantai3d-online-editor/js/main.js`), default `pomAlpha=2`
(treat only `alpha <= 0.004` as empty so anti-aliased edge pixels stay attached
to foreground depth, discard hits on the `depth <= 0.001` floor so no ghost
outline can appear at `z = 0`, and reject silhouette cliff entries deeper than
`dstep * 1.5`), default `pomMode=0` (`3.0x` overshoot, with `1.5x` and `clean`
secant+cliff modes available via `p`), clamp transparent and steep-cliff
neighbors in `normal()`, and enable UV bounds clamping in `textureDepth()`.

## Evidence

Measured on `0622_4453_pwekirjjthqi_v73.png` (16-bit depth units `0..65535`):

| metric | previous (`Z:\dp2`) | v3 (`erode=4`, full-rim blur) | v4 (`erode=2.5, bleed=0`) | v5 (`erode=3.0, bleed=1, smooth=4`) |
|---|---|---|---|---|
| Opaque pixels modified | — | 9.9% | 6.0% | **7.7%** (thin-only sparse blur) |
| Pixels outside `alpha > 0` | ~20,000+ | 6,995 | 0 | **6,995** (1 px rim) |
| Handgun barrel (`y=112..158`) ripple | ±0.015 | ±0.002 | ±0.002 | **±0.002** |
| Output PNG size | 464 KB | 414 KB | 414 KB | **419 KB** |
| Post-process time (CPU, `0622`) | ~50–100 ms | ~259 ms | 82 ms | **93 ms** |

## Consequences

- Silhouette rims are flat and free of DP2 backdrop roll-off and `d_out=2..3`
  crunchy halos, while thin strands (antennas, hair tips, barrels) retain their
  own depth.
- Output PNGs stay slightly smaller because the noisy outer fringe is eliminated
  and the far background remains exact `0`.
- Existing assets can still be previewed with legacy shader modes via `p` and
  `P` hotkeys in the online editor.
