# ADR-0003: Canonical focal length referenced to image height, not width

- **Status:** Accepted
- **Date:** 2026-12-15
- **Keywords:** fov_k, focal-length, aspect-ratio, portrait, depth-range, compression
- **Touches:** `depth_stage.py` (`run`: `f_ref` in `infer_one` and `post_one`), `pipeline.py`, `config.example.json`, `README.md`

## Context

`f_ref = fov_k * width` (fov_k = 1.8) rescaled DP2's metric depth to a virtual
camera. Depth relief scales with `z ~ f_ref * H_real / bbox_h_px`, so encoded
spread ~ `W / bbox_h`. Every sprite's alpha bbox fills the full canvas height
(`bbox_h/H = 1.00` in all buckets), so spread ~ aspect ratio: portrait sprites
came out compressed.

## Decision

`f_ref = fov_k * height` at both places. `fov_k` default **1.15** (was 1.8),
calibrated as 1.8 x median input aspect ratio (0.637) so the median sprite keeps
its previous spread. Existing `config.json` values of `fov_k: 1.8` must be
changed (the local config was updated).

Rejected: `sqrt(W*H)` as reference. It leaves spread ~ `sqrt(AR)` (a 0.5 aspect
sprite would still get ~0.7x of a square one), so it only half-fixes the bias.

## Evidence

Old renders (`Z:\dp2`, 1739 images), p1-p99 R-channel spread inside alpha, 8-bit levels:

| aspect W/H | n | median spread |
|---|---|---|
| < 0.5 | 352 | 19.1 |
| 0.5-0.7 | 729 | 31.8 |
| 0.7-0.9 | 453 | 43.6 |
| 0.9-1.2 | 184 | 51.2 |
| > 1.2 | 21 | 58.9 |

log-log slope vs aspect = **1.12** (r = 0.63).

After the change (random 120 images re-rendered, `_tmp/verify_fovk.py`):

| aspect W/H | n | median spread |
|---|---|---|
| < 0.5 | 16 | 36.1 |
| 0.5-0.7 | 53 | 34.9 |
| 0.7-0.9 | 35 | 34.3 |
| > 0.9 | 16 | 35.1 |

slope = **-0.04**.

## Consequences

- Depth spread is now aspect-independent; narrow portraits get ~1.9x more depth
  than before, wide ones ~0.6x less. Full catalogue must be re-rendered to apply.
- Assumes the character fills the canvas height (true for all 1739 inputs). If
  that stops being true, reference the alpha bbox height instead.
- The height clamp (0.5-2.5 m) uses the same `f_ref`, so it stays consistent.
- Several sampled images still hit the tone-shoulder warnings; unrelated to
  this change.
